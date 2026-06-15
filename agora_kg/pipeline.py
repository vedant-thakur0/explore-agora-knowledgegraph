"""Main pipeline orchestrator.

``AgoraCausalRAG`` wires every component together: data loading/alignment, section
parsing, extraction, two-pass graph construction + persistence, query-system setup, and
answering. Logic preserved from the monolith's ``AgoraCausalRAG``.
"""

from __future__ import annotations

import os

from .config import UltraConfig
from .extraction import LegalTripleExtractor, StrategyRiskLinker
from .formatting import ResultFormatter
from .graph import UltraGraphBuilder
from .ingestion import FastDocumentLoader, SectionParser
from .llm import ConstrainedReasoner, MistralWrapper, QueryOrchestrator
from .retrieval import EnhancedCausalRetriever, QueryParser, TopicIndex
from .schema import QueryResult
from .visualization import GraphVisualizer


class AgoraCausalRAG:
    """Main pipeline orchestrator"""

    def __init__(self, config: UltraConfig):
        self.config = config

        self.canonicalizer = None
        self.section_parser = None
        self.extractor = None
        self.risk_linker = None
        self.graph_builder = None
        self.retriever = None
        self.llm = None
        self.reasoner = None
        self.query_parser = None
        self.orchestrator = None
        self.visualizer = None

        self.documents = None
        self.sections_map = None

    def initialize(self, load_llm: bool = True):
        """Initialize all components"""

        print("\n" + "="*70)
        print("INITIALIZING AGORA CAUSAL GRAPH-RAG SYSTEM")
        print("="*70 + "\n")

        print("1. Initializing data loaders...")
        self.canonicalizer = FastDocumentLoader(self.config) # DocumentCanonicalizer(self.config)
        self.section_parser = SectionParser()
        print("Data loaders ready")

        print("\n2. Initializing extractors...")
        self.risk_linker = StrategyRiskLinker()

        if load_llm:
            print("Loading LLM (this may take a few minutes)...")
            self.llm = MistralWrapper(self.config)
            self.llm.load_model()
            self.extractor = LegalTripleExtractor(self.config, self.llm.llm)
        else:
            print("LLM not loaded, will use rule-based extraction only")
            self.extractor = LegalTripleExtractor(self.config, None)

        print("Extractors ready")

        print("\n3. Initializing graph builder...")
        self.graph_builder = UltraGraphBuilder(self.config)
        print("Graph builder ready")

        print("\n4. Initializing query components...")
        self.query_parser = QueryParser()
        print("Query parser ready")

        print("\n" + "="*70)
        print("INITIALIZATION COMPLETE")
        print("="*70)

    def build_graph(self):
        """Execute full graph construction pipeline"""

        print("\n" + "="*70)
        print("STARTING GRAPH CONSTRUCTION PIPELINE")
        print("="*70)

        print("\n PHASE 1: Document Loading and Alignment")
        print("-"*70)
        self.canonicalizer.load_data()
        self.documents = self.canonicalizer.align_documents()

        print("\n PHASE 2: Section Parsing")
        print("-"*70)
        self.sections_map = {}

        for doc_id, doc_data in self.documents.items():
            if doc_data['plaintext_path'] and os.path.exists(doc_data['plaintext_path']):
                with open(doc_data['plaintext_path'], 'r', encoding='utf-8') as f:
                    plaintext = f.read()

                sections = self.section_parser.parse_document(plaintext, doc_id)
                self.sections_map[doc_id] = sections
                print(f"   Parsed {len(sections)} sections from {doc_id}")

        print(f"\n Parsed sections for {len(self.sections_map)} documents")

        print("\n PHASE 3: Graph Construction")
        print("-"*70)
        self.graph_builder.build_from_documents(
            self.documents,
            self.sections_map,
            self.extractor,
            self.risk_linker
        )

        print("\n PHASE 4: Saving Graph")
        print("-"*70)
        self.graph_builder.save_graph()

        print("\n" + "="*70)
        print("GRAPH CONSTRUCTION PIPELINE COMPLETE")
        print("="*70)

    def load_existing_graph(self):
        """Load previously built graph"""
        print("\nLoading existing graph...")
        self.graph_builder.load_graph()

    def setup_query_system(self):
        """Setup query system components"""

        print("\nSetting up query system...")

        topic_index = TopicIndex(self.graph_builder.graph)
        self.retriever = EnhancedCausalRetriever(
            self.graph_builder.graph,
            self.config,
            topic_index=topic_index,
        )

        if self.llm:
            self.reasoner = ConstrainedReasoner(self.llm)
        else:
            print("LLM not available, answers will be limited")
            self.reasoner = None

        self.orchestrator = QueryOrchestrator(
            self.retriever,
            self.reasoner,
            self.query_parser
        )

        self.visualizer = GraphVisualizer(self.graph_builder.graph)

        print("Query system ready")

    def query(self, question: str, visualize: bool = True) -> QueryResult:
        """Answer a query"""

        if not self.orchestrator:
            self.setup_query_system()

        result = self.orchestrator.answer_query(question)

        # Print result
        print(ResultFormatter.format_result(result))

        if visualize and result.sources:
            paths = self.retriever.expand_causal_paths(
                [s['segment_id'] for s in result.sources],
                max_hops=3
            )
            if paths:
                self.visualizer.visualize_query_result(result, paths[:5])

        return result

    def get_graph_stats(self):
        """Get graph statistics"""

        g = self.graph_builder.graph

        stats = {
            'total_nodes': g.number_of_nodes(),
            'total_edges': g.number_of_edges(),
            'node_types': {},
            'edge_types': {}
        }

        for node_id, node_data in g.nodes(data=True):
            node_type = node_data['type']
            stats['node_types'][node_type] = stats['node_types'].get(node_type, 0) + 1

        for u, v, edge_data in g.edges(data=True):
            edge_type = edge_data['type']
            stats['edge_types'][edge_type] = stats['edge_types'].get(edge_type, 0) + 1

        print("\n" + "="*70)
        print("GRAPH STATISTICS")
        print("="*70)
        print(f"\nTotal Nodes: {stats['total_nodes']}")
        print(f"Total Edges: {stats['total_edges']}")

        print("\nNode Types:")
        for node_type, count in sorted(stats['node_types'].items()):
            print(f"  {node_type}: {count}")

        print("\nEdge Types:")
        for edge_type, count in sorted(stats['edge_types'].items()):
            print(f"  {edge_type}: {count}")

        return stats
