"""Query engine and graph retrieval.

Topic-first, two-stage causal-path retrieval over the built graph:
``TopicIndex`` pre-maps themes → segments; ``QueryParser`` extracts intent and entities;
``EnhancedCausalRetriever`` scores nodes, expands simple paths, classifies and ranks them,
and pulls segment text. Logic preserved from the monolith.

This module is intentionally LLM-agnostic: it returns ``CausalPath`` objects and segment
text; reasoning over them lives in the LLM layer (see ``QueryOrchestrator`` /
``ConstrainedReasoner``).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Dict, List, Optional

import networkx as nx
import spacy

from .config import UltraConfig
from .schema import CausalPath, Edge, EdgeType, Node, NodeType


class TopicIndex:
    """
    Pre-built index that maps Theme nodes to their member Segments,
    enabling fast topic-first retrieval.
    """
    def __init__(self, graph: nx.MultiDiGraph):
        self.graph = graph
        self.theme_to_segments: Dict[str, List[str]] = defaultdict(list)
        self.theme_embeddings: Dict[str, str] = {}  # theme_id → theme name
        self._build_index()

    def _build_index(self):
        """Walk CLASSIFIED_AS edges to populate theme→segment mapping."""
        for u, v, data in self.graph.edges(data=True):
            if data.get('type') == 'CLASSIFIED_AS':
                # u=Segment, v=Theme
                self.theme_to_segments[v].append(u)
        theme_nodes = [n for n, d in self.graph.nodes(data=True) if d.get('type') == 'Theme']
        for t in theme_nodes:
            props = self.graph.nodes[t].get('properties') or {}
            self.theme_embeddings[t] = str(props.get('name', '')).lower()
        print(f"[TopicIndex] Built index: {len(self.theme_to_segments)} themes, "
              f"{sum(len(v) for v in self.theme_to_segments.values())} segment mappings")

    def get_relevant_segments(self, query: str, top_p: int = 5) -> List[str]:
        """
        Stage 1: Score all Theme nodes against the query (keyword overlap on theme name).
        Stage 2: Return all Segment node IDs that belong to the top_p themes.
        """
        query_terms = set(query.lower().split())
        theme_scores = []
        for theme_id, theme_name in self.theme_embeddings.items():
            theme_terms = set(theme_name.split())
            score = len(query_terms & theme_terms)
            # Also give partial credit if any query term is a substring of theme name
            score += sum(0.5 for qt in query_terms if qt in theme_name)
            if score > 0:
                theme_scores.append((score, theme_id))

        theme_scores.sort(reverse=True)
        top_themes = [tid for _, tid in theme_scores[:top_p]]

        candidate_segments = []
        for theme_id in top_themes:
            candidate_segments.extend(self.theme_to_segments[theme_id])

        return list(set(candidate_segments))  # deduplicate


class QueryParser:
    """Parse user queries to identify intent and target entities"""

    def __init__(self):
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except:
            self.nlp = None

        self.intent_patterns = {
            'why': r'\b(why|reason|purpose|justify)\b',
            'what': r'\b(what|which|describe)\b',
            'who': r'\b(who|whom|actor)\b',
            'how': r'\b(how|method|process)\b',
            'counterfactual': r'\b(if|suppose|hypothetical|repeal|remove)\b'
        }

    def parse(self, query: str) -> Dict:
        """Parse query into structured representation"""

        doc = self.nlp(query.lower()) if self.nlp else None

        intent = self._identify_intent(query)

        entities = {
            'actors': [],
            'actions': [],
            'domains': [],
            'risks': [],
            'strategies': []
        }

        if doc:
            for ent in doc.ents:
                if ent.label_ in ['ORG', 'PERSON']:
                    entities['actors'].append(ent.text)
                elif ent.label_ in ['GPE', 'LOC']:
                    entities['domains'].append(ent.text)

            noun_phrases = [chunk.text for chunk in doc.noun_chunks]
        else:
            noun_phrases = []

        risk_keywords = ['bias', 'privacy', 'security', 'safety', 'transparency']
        for kw in risk_keywords:
            if kw in query.lower():
                entities['risks'].append(kw.capitalize())

        strategy_keywords = ['evaluation', 'disclosure', 'assessment', 'monitoring', 'audit']
        for kw in strategy_keywords:
            if kw in query.lower():
                entities['strategies'].append(kw.capitalize())

        return {
            'original': query,
            'intent': intent,
            'entities': entities,
            'noun_phrases': noun_phrases
        }

    def _identify_intent(self, query: str) -> str:
        """Identify primary query intent"""
        query_lower = query.lower()

        for intent, pattern in self.intent_patterns.items():
            if re.search(pattern, query_lower):
                return intent

        return 'descriptive'


class EnhancedCausalRetriever:
    """Retrieve causal paths from graph with topic-based optimization"""

    def __init__(self, graph: nx.MultiDiGraph, config: UltraConfig, csv_loader=None, topic_index: TopicIndex = None):
        self.graph = graph
        self.config = config
        self.csv_loader = csv_loader
        self.topic_index = topic_index

    def find_relevant_nodes(self, query_parsed: Dict) -> List[str]:
        """Find nodes relevant to query using two-stage topic-filtered retrieval"""
        return self._find_relevant_nodes(query_parsed['entities'], query=query_parsed['original'])

    def _find_relevant_nodes(self, entities: Dict, top_k: int = 30, query: str = "") -> List[str]:
        """
        Two-stage retrieval:
          Stage 1 — if TopicIndex is available, retrieve candidate segments from top_p themes.
          Stage 2 — score only those candidate segments (plus all non-Segment nodes) against the query.
        Falls back to full scan if no TopicIndex is set.
        """
        # Stage 1: narrow candidate pool via topic index
        if self.topic_index and query:
            candidate_seg_ids = set(self.topic_index.get_relevant_segments(query, top_p=self.config.top_p_topics))
            # If no themes matched, fall back to all segments
            if not candidate_seg_ids:
                candidate_seg_ids = None
        else:
            candidate_seg_ids = None

        scored_nodes = []
        for node_id, node_data in self.graph.nodes(data=True):
            node_type = node_data.get('type', '')

            # For Segment nodes: skip if not in the candidate pool (when pool is active)
            if node_type == 'Segment' and candidate_seg_ids is not None:
                if node_id not in candidate_seg_ids:
                    continue

            # Score the node (keeping existing scoring logic)
            score = 0
            node_props = node_data.get('properties', {})
            node_name = str(node_props.get('name', '')).lower()
            node_text = str(node_props.get('text', '')).lower()

            for actor in entities.get('actors', []):
                if actor.lower() in node_name or actor.lower() in node_text:
                    score += 1
                    break

            for domain in entities.get('domains', []):
                if domain.lower() in node_text:
                    score += 1
                    break

            for risk in entities.get('risks', []):
                if risk.lower() in node_name:
                    score += 1
                    break

            for strategy in entities.get('strategies', []):
                if strategy.lower() in node_name:
                    score += 1
                    break

            if score > 0:
                scored_nodes.append({
                    'node_id': node_id,
                    'score': score,
                    'type': node_type
                })

        # Sort by score and return top_k node_ids
        scored_nodes.sort(key=lambda x: x['score'], reverse=True)
        relevant_nodes = [n['node_id'] for n in scored_nodes[:top_k]]

        if not relevant_nodes:
            relevant_nodes = self._keyword_search(query if query else str(entities))

        return relevant_nodes

    def _keyword_search(self, query: str) -> List[str]:
        """Fallback keyword search in node properties"""

        keywords = query.lower().split()
        matching_nodes = []

        for node_id, node_data in self.graph.nodes(data=True):
            node_props = node_data.get('properties', {})
            node_str = json.dumps(node_props).lower()

            matches = sum(1 for kw in keywords if kw in node_str)
            if matches >= 2:
                matching_nodes.append(node_id)

        return matching_nodes

    def expand_causal_paths(self, seed_nodes: List[str], max_hops: int = 4) -> List[CausalPath]:
        """Expand seed nodes into causal paths"""

        paths = []

        for seed in seed_nodes:
            for target in seed_nodes:
                if seed != target:
                    try:
                        for path_nodes in nx.all_simple_paths(
                            self.graph,
                            seed,
                            target,
                            cutoff=max_hops
                        ):
                            if len(path_nodes) > 1:
                                causal_path = self._path_to_causal_path(path_nodes)
                                if causal_path:
                                    paths.append(causal_path)
                    except nx.NetworkXNoPath:
                        continue

        return paths

    def _path_to_causal_path(self, node_ids: List[str]) -> Optional[CausalPath]:
        """Convert node path to CausalPath object"""

        nodes = []
        edges = []
        confidences = []

        for node_id in node_ids:
            node_data = self.graph.nodes[node_id]

            node = Node(
                id=node_id,
                type=NodeType(node_data['type']),
                properties=node_data.get('properties', {}),
                source=node_data.get('source', 'unknown'),
                confidence=node_data.get('confidence', 0.5)
            )
            nodes.append(node)
            confidences.append(node.confidence)

        for i in range(len(node_ids) - 1):
            source_id = node_ids[i]
            target_id = node_ids[i + 1]

            edge_data_list = self.graph.get_edge_data(source_id, target_id)
            if edge_data_list:
                edge_key = list(edge_data_list.keys())[0]
                edge_data = edge_data_list[edge_key]

                edge = Edge(
                    source_id=source_id,
                    target_id=target_id,
                    type=EdgeType(edge_data['type']),
                    justification_segment_id=edge_data.get('justification_segment_id'),
                    extraction_method=edge_data.get('extraction_method', 'unknown'),
                    confidence=edge_data.get('confidence', 0.5),
                    properties=edge_data.get('properties', {})
                )
                edges.append(edge)
                confidences.append(edge.confidence)

        if not edges:
            return None

        path_type = self._classify_path_type(nodes, edges)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return CausalPath(
            nodes=nodes,
            edges=edges,
            confidence=avg_confidence,
            path_type=path_type
        )

    def _classify_path_type(self, nodes: List[Node], edges: List[Edge]) -> str:
        """Classify the type of causal path"""

        edge_types = [e.type for e in edges]

        if EdgeType.MITIGATED_BY in edge_types:
            return 'causal'
        elif EdgeType.ENFORCED_BY in edge_types:
            return 'enforcement'
        else:
            return 'descriptive'

    def rank_paths(self, paths: List[CausalPath]) -> List[CausalPath]:
        """Rank paths by relevance and confidence"""

        priority = {'causal': 3, 'enforcement': 2, 'descriptive': 1}

        sorted_paths = sorted(
            paths,
            key=lambda p: (priority.get(p.path_type, 0), p.confidence),
            reverse=True
        )

        return sorted_paths

    def retrieve_segment_text(self, segment_ids: List[str]) -> List[Dict]:
        """Retrieve full text for segments"""

        segments = []

        for seg_id in segment_ids:
            if self.graph.has_node(seg_id):
                node_data = self.graph.nodes[seg_id]
                props = node_data.get('properties', {})

                doc_id = self._get_document_for_segment(seg_id)
                doc_data = self.graph.nodes.get(doc_id, {})
                doc_props = doc_data.get('properties', {})

                segments.append({
                    'segment_id': seg_id,
                    'text': props.get('text', ''),
                    'document': doc_props.get('name', 'Unknown'),
                    'position': props.get('position', 0)
                })

        return segments

    def _get_document_for_segment(self, segment_id: str) -> Optional[str]:
        """Find parent document for a segment"""

        for pred in self.graph.predecessors(segment_id):
            pred_data = self.graph.nodes[pred]
            if pred_data['type'] == 'Document':
                return pred
            else:
                return self._get_document_for_segment(pred)

        return None
