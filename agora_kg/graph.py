"""Graph construction.

Builds and manages the causal knowledge graph (a NetworkX ``MultiDiGraph``) using a
two-pass architecture: Pass 1 adds documents/sections/segments and extracts legal
triples; Pass 2 adds bridge edges (authority, risk, strategy, theme) and cross-references.
Also handles pickle/JSON persistence. Logic preserved from the monolith's
``UltraGraphBuilder``.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections import defaultdict
from typing import Dict

import networkx as nx
import pandas as pd

from .config import UltraConfig
from .extraction import LegalTripleExtractor, StrategyRiskLinker
from .schema import Edge, EdgeType, LegalTriple, Node, NodeType


class UltraGraphBuilder:
    """Build and manage the causal knowledge graph with schema redesign"""

    def __init__(self, config: UltraConfig):
        self.config = config
        self.graph = nx.MultiDiGraph()
        self.node_registry = {}
        self.stats = {
            'nodes_added': 0,
            'edges_added': 0,
            'duplicates_avoided': 0,
            'addresses_edges': 0,
            'implements_edges': 0,
            'cross_references_edges': 0,
            'classified_as_edges': 0,
            'scoped_to_edges': 0
        }

    def add_node(self, node: Node, deduplicate: bool = True) -> str:
        """Add node to graph with deduplication"""

        if deduplicate:
            hash_key = self._compute_node_hash(node)

            if hash_key in self.node_registry:
                self.stats['duplicates_avoided'] += 1
                return self.node_registry[hash_key]

        self.graph.add_node(
            node.id,
            type=node.type.value,
            properties=node.properties,
            source=node.source,
            confidence=node.confidence,
            created_at=node.created_at.isoformat()
        )

        if deduplicate:
            self.node_registry[hash_key] = node.id

        self.stats['nodes_added'] += 1
        return node.id

    def add_edge(self, edge: Edge) -> bool:
        """Add edge to graph with provenance"""

        if not self.graph.has_node(edge.source_id):
            return False

        if not self.graph.has_node(edge.target_id):
            return False

        # Edge types that do not require a segment-level justification
        no_justification = (
            EdgeType.CONTAINS,
            EdgeType.SUBSECTION_OF,
            EdgeType.SCOPED_TO,
            EdgeType.CROSS_REFERENCES,
        )
        if edge.type not in no_justification:
            if not edge.justification_segment_id:
                return False

        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            key=edge.type.value,
            type=edge.type.value,
            justification_segment_id=edge.justification_segment_id,
            extraction_method=edge.extraction_method,
            confidence=edge.confidence,
            properties=edge.properties,
            created_at=edge.created_at.isoformat()
        )

        self.stats['edges_added'] += 1
        return True

    def build_from_documents(self, documents: Dict,
                            sections_map: Dict,
                            extractor: LegalTripleExtractor,
                            risk_linker: StrategyRiskLinker):
        """Build complete graph from ingested data using two-pass architecture"""

        print("\n" + "="*70)
        print("BUILDING CAUSAL KNOWLEDGE GRAPH")
        print("="*70)

        # Pass 1: Entity stats and basic structure
        self._pass1_entity_stats(documents, sections_map, extractor)

        # Pass 2: Build graph with new bridge edges
        self._pass2_build_graph(documents, sections_map, extractor, risk_linker)

        print("\n" + "="*70)
        print("GRAPH CONSTRUCTION COMPLETE")
        print("="*70)
        self._print_stats()

    def _pass1_entity_stats(self, documents: Dict, sections_map: Dict, extractor: LegalTripleExtractor):
        """Pass 1: Collect entity statistics and build basic structure"""
        print("\nPASS 1: Entity Statistics & Basic Structure")

        for doc_id, doc_data in documents.items():
            print(f"Processing: {doc_data['casual_name'] or doc_data['official_name']}")

            # Add Document Node
            doc_node = Node(
                id=doc_id,
                type=NodeType.DOCUMENT,
                properties={
                    'name': doc_data['official_name'],
                    'casual_name': doc_data['casual_name'],
                    'jurisdiction': doc_data['jurisdiction'],
                    'authority': doc_data['authority'],
                    'summary': doc_data['short_summary']
                },
                source='csv',
                confidence=1.0
            )
            self.add_node(doc_node)

            # Add Section Nodes
            if doc_id in sections_map:
                for section in sections_map[doc_id]:
                    section_node = Node(
                        id=section['id'],
                        type=NodeType.SECTION,
                        properties={
                            'number': section['number'],
                            'title': section['title'],
                            'text': section['text'][:500]
                        },
                        source='parsed',
                        confidence=0.95
                    )
                    self.add_node(section_node)

                    self.add_edge(Edge(
                        source_id=doc_id,
                        target_id=section['id'],
                        type=EdgeType.CONTAINS,
                        justification_segment_id=None,
                        extraction_method='rule',
                        confidence=1.0
                    ))

            # Add Segment Nodes and extract triples
            for segment_data in doc_data['segments']:
                seg_id = segment_data['segment_id']

                if segment_data.get('non_operative'):
                    continue

                segment_node = Node(
                    id=seg_id,
                    type=NodeType.SEGMENT,
                    properties={
                        'text': segment_data['text'],
                        'position': segment_data['position'],
                        'summary': segment_data.get('summary', '')
                    },
                    source='csv',
                    confidence=1.0
                )
                self.add_node(segment_node)

                self.add_edge(Edge(
                    source_id=doc_id,
                    target_id=seg_id,
                    type=EdgeType.CONTAINS,
                    justification_segment_id=None,
                    extraction_method='rule',
                    confidence=1.0
                ))

                # Extract Legal Triples
                triples = extractor.extract_triples(
                    segment_data['text'],
                    seg_id,
                    use_llm=False
                )

                for triple in triples:
                    self._add_triple_to_graph(triple, seg_id)

    def _pass2_build_graph(self, documents: Dict, sections_map: Dict, extractor: LegalTripleExtractor, risk_linker: StrategyRiskLinker):
        """Pass 2: Add bridge edges and cross-references"""
        print("\nPASS 2: Bridge Edges & Cross-References")

        for doc_id, doc_data in documents.items():
            # Add Authority edge if present
            if doc_data.get('authority') and not pd.isna(doc_data['authority']):
                auth_name = str(doc_data['authority']).strip()
                if auth_name:
                    auth_id = f"auth_{hashlib.md5(auth_name.encode()).hexdigest()[:10]}"
                    auth_node = Node(
                        id=auth_id,
                        type=NodeType.AUTHORITY,
                        properties={'name': auth_name},
                        source='csv',
                        confidence=1.0
                    )
                    self.add_node(auth_node)

                    self.add_edge(Edge(
                        source_id=doc_id,
                        target_id=auth_id,
                        type=EdgeType.SCOPED_TO,
                        justification_segment_id=None,
                        extraction_method='rule',
                        confidence=1.0
                    ))
                    self.stats['scoped_to_edges'] += 1

            # Process segments for new bridge edges
            for segment_data in doc_data['segments']:
                seg_id = segment_data['segment_id']
                if segment_data.get('non_operative'):
                    continue

                # Add segment-level risk, strategy, and theme links
                self._add_segment_risk_links(segment_data, seg_id)
                self._add_segment_strategy_links(segment_data, seg_id)
                self._add_segment_theme_links(segment_data, seg_id)

            # Keep existing document-level risk-strategy links
            risk_links = risk_linker.create_links(doc_data['tags'])
            for risk, strategy, conf in risk_links:
                self._add_risk_strategy_link(risk, strategy, conf, doc_id)

        # Add cross-reference edges after all segments are processed
        self._add_cross_reference_edges()

    def _add_triple_to_graph(self, triple: LegalTriple, segment_id: str):
        """Add legal triple as nodes and edges"""

        actor_id = f"actor_{Node.semantic_hash(triple.actor)}"
        actor_node = Node(
            id=actor_id,
            type=NodeType.ACTOR,
            properties={'name': triple.actor},
            source='llm' if triple.confidence > 0.8 else 'rule',
            confidence=triple.confidence
        )
        self.add_node(actor_node)

        action_id = f"action_{Node.semantic_hash(triple.action)}"
        action_node = Node(
            id=action_id,
            type=NodeType.ACTION,
            properties={
                'name': triple.action,
                'modality': triple.modality,
                'deadline': triple.deadline
            },
            source='llm' if triple.confidence > 0.8 else 'rule',
            confidence=triple.confidence
        )
        self.add_node(action_node)

        object_id = f"object_{Node.semantic_hash(triple.object)}"
        object_node = Node(
            id=object_id,
            type=NodeType.OBJECT,
            properties={'name': triple.object},
            source='llm' if triple.confidence > 0.8 else 'rule',
            confidence=triple.confidence
        )
        self.add_node(object_node)

        self.add_edge(Edge(
            source_id=segment_id,
            target_id=actor_id,
            type=EdgeType.IMPOSES_DUTY_ON,
            justification_segment_id=segment_id,
            extraction_method='llm' if triple.confidence > 0.8 else 'rule',
            confidence=triple.confidence
        ))

        self.add_edge(Edge(
            source_id=segment_id,
            target_id=action_id,
            type=EdgeType.REQUIRES_ACTION,
            justification_segment_id=segment_id,
            extraction_method='llm' if triple.confidence > 0.8 else 'rule',
            confidence=triple.confidence
        ))

        self.add_edge(Edge(
            source_id=action_id,
            target_id=object_id,
            type=EdgeType.TARGETS,
            justification_segment_id=segment_id,
            extraction_method='llm' if triple.confidence > 0.8 else 'rule',
            confidence=triple.confidence
        ))

    def _add_risk_strategy_link(self, risk: str, strategy: str, confidence: float, doc_id: str):
        """Add risk factor → strategy link"""

        risk_id = f"risk_{Node.semantic_hash(risk)}"
        strategy_id = f"strategy_{Node.semantic_hash(strategy)}"

        risk_node = Node(
            id=risk_id,
            type=NodeType.RISK_FACTOR,
            properties={'name': risk},
            source='csv',
            confidence=1.0
        )
        self.add_node(risk_node)

        strategy_node = Node(
            id=strategy_id,
            type=NodeType.STRATEGY,
            properties={'name': strategy},
            source='csv',
            confidence=1.0
        )
        self.add_node(strategy_node)

        self.add_edge(Edge(
            source_id=risk_id,
            target_id=strategy_id,
            type=EdgeType.MITIGATED_BY,
            justification_segment_id=doc_id,
            extraction_method='rule',
            confidence=confidence
        ))

    def _add_segment_risk_links(self, seg, seg_id):
        """Add segment-level risk factor links"""
        for risk in seg.get('risk_factors', []):
            risk_id = f"risk_{hashlib.md5(risk.encode()).hexdigest()[:10]}"
            risk_node = Node(
                id=risk_id,
                type=NodeType.RISK_FACTOR,
                properties={'name': risk},
                source='csv',
                confidence=1.0
            )
            self.add_node(risk_node)

            self.add_edge(Edge(
                source_id=seg_id,
                target_id=risk_id,
                type=EdgeType.ADDRESSES,
                justification_segment_id=seg_id,
                extraction_method='rule',
                confidence=0.9
            ))
            self.stats['addresses_edges'] += 1

    def _add_segment_strategy_links(self, seg, seg_id):
        """Add segment-level strategy links"""
        for strategy in seg.get('strategies', []):
            strategy_id = f"strategy_{hashlib.md5(strategy.encode()).hexdigest()[:10]}"
            strategy_node = Node(
                id=strategy_id,
                type=NodeType.STRATEGY,
                properties={'name': strategy},
                source='csv',
                confidence=1.0
            )
            self.add_node(strategy_node)

            self.add_edge(Edge(
                source_id=seg_id,
                target_id=strategy_id,
                type=EdgeType.IMPLEMENTS,
                justification_segment_id=seg_id,
                extraction_method='rule',
                confidence=0.9
            ))
            self.stats['implements_edges'] += 1

    def _add_segment_theme_links(self, seg, seg_id):
        """Add segment-level theme classification links"""
        for theme in seg.get('application_tags', []):
            theme_id = f"theme_{hashlib.md5(theme.encode()).hexdigest()[:10]}"
            theme_node = Node(
                id=theme_id,
                type=NodeType.THEME,
                properties={'name': theme},
                source='csv',
                confidence=1.0
            )
            self.add_node(theme_node)

            self.add_edge(Edge(
                source_id=seg_id,
                target_id=theme_id,
                type=EdgeType.CLASSIFIED_AS,
                justification_segment_id=seg_id,
                extraction_method='rule',
                confidence=1.0
            ))
            self.stats['classified_as_edges'] += 1

    def _add_cross_reference_edges(self):
        """Add cross-reference edges between segments sharing themes across documents"""
        theme_to_segments = defaultdict(list)

        # Collect all CLASSIFIED_AS edges
        for u, v, data in self.graph.edges(data=True):
            if data.get('type') == 'CLASSIFIED_AS':
                theme_to_segments[v].append(u)  # v=theme, u=segment

        # For each theme, add cross-references between segments from different documents
        for theme_id, segments in theme_to_segments.items():
            if len(segments) < 2:
                continue

            # Group segments by document
            doc_groups = defaultdict(list)
            for seg_id in segments:
                doc_id = seg_id.split('_seg_')[0]
                doc_groups[doc_id].append(seg_id)

            # Cross-reference between different documents only
            all_docs = list(doc_groups.keys())
            for i, doc1 in enumerate(all_docs):
                for doc2 in all_docs[i+1:]:
                    segs1 = doc_groups[doc1]
                    segs2 = doc_groups[doc2]

                    # Limit cross-references to avoid explosion
                    max_refs_per_seg = 3
                    refs_added = 0

                    for seg1 in segs1:
                        if refs_added >= max_refs_per_seg:
                            break
                        for seg2 in segs2:
                            if refs_added >= max_refs_per_seg:
                                break
                            # Add bidirectional edges
                            self.add_edge(Edge(
                                source_id=seg1,
                                target_id=seg2,
                                type=EdgeType.CROSS_REFERENCES,
                                justification_segment_id=None,
                                extraction_method='rule',
                                confidence=0.7
                            ))
                            self.add_edge(Edge(
                                source_id=seg2,
                                target_id=seg1,
                                type=EdgeType.CROSS_REFERENCES,
                                justification_segment_id=None,
                                extraction_method='rule',
                                confidence=0.7
                            ))
                            self.stats['cross_references_edges'] += 2
                            refs_added += 1

    def _print_stats(self):
        """Print comprehensive graph statistics"""
        print(f"Nodes: {self.stats['nodes_added']}")
        print(f"Edges: {self.stats['edges_added']}")
        print(f"Duplicates avoided: {self.stats['duplicates_avoided']}")
        print(f"Addresses edges: {self.stats['addresses_edges']}")
        print(f"Implements edges: {self.stats['implements_edges']}")
        print(f"Cross-references edges: {self.stats['cross_references_edges']}")
        print(f"Classified-as edges: {self.stats['classified_as_edges']}")
        print(f"Scoped-to edges: {self.stats['scoped_to_edges']}")

    def _compute_node_hash(self, node: Node) -> str:
        """Compute hash for node deduplication"""
        key_str = f"{node.type.value}:"

        if 'name' in node.properties:
            key_str += node.properties['name']
        elif 'text' in node.properties:
            key_str += node.properties['text'][:100]
        else:
            key_str += str(node.properties)

        return Node.semantic_hash(key_str)

    def save_graph(self):
        """Persist graph to disk"""
        print(f"\nSaving graph to {self.config.graph_pickle_path}...")

        with open(self.config.graph_pickle_path, 'wb') as f:
            pickle.dump(self.graph, f)

        graph_data = nx.node_link_data(self.graph)
        with open(self.config.graph_json_path, 'w') as f:
            json.dump(graph_data, f, indent=2)

        print("Graph saved")

    def load_graph(self):
        """Load graph from disk"""
        print(f"Loading graph from {self.config.graph_pickle_path}...")

        with open(self.config.graph_pickle_path, 'rb') as f:
            self.graph = pickle.load(f)

        print(f"Loaded graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
