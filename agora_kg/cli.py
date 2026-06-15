"""Command-line entry point and bundled example.

Run with ``python -m agora_kg.cli --demo`` to execute the bundled example (loads an
existing graph and runs sample queries). Behaviour preserved from the monolith's
``example_usage()`` and ``__main__`` block.
"""

from __future__ import annotations

import argparse

from .config import config
from .formatting import ResultFormatter
from .pipeline import AgoraCausalRAG


def example_usage():
    """Example usage of the system"""

    print("\n" + "="*70)
    print("AGORA CAUSAL GRAPH-RAG EXAMPLE USAGE")
    print("="*70)

    rag = AgoraCausalRAG(config)

    # print("\n[Option 1] Building new graph from scratch...")
    # rag.initialize(load_llm=False)
    # rag.build_graph()

    print("\n[Option 2] Loading existing graph...")
    rag.initialize(load_llm=True)
    rag.load_existing_graph()

    rag.get_graph_stats()

    rag.setup_query_system()

    # Queries
    example_queries = [
        "Why does U.S. law require AI evaluation in transportation?",
        "Which documents impose duties on the Secretary of Defense related to AI?",
        "What risk factors justify mandatory AI disclosure?",
        "What strategies are used to mitigate bias risks?"
    ]

    print("\n" + "="*70)
    print("RUNNING EXAMPLE QUERIES")
    print("="*70)

    for query in example_queries:
        try:
            result = rag.query(query, visualize=True)

            result_json = ResultFormatter.format_as_json(result)
            with open(f'result_{hash(query) % 10000}.json', 'w') as f:
                f.write(result_json)

        except Exception as e:
            print(f"Error processing query: {e}")
            continue

    print("\n" + "="*70)
    print("EXAMPLE USAGE COMPLETE")
    print("="*70)


def main():
    parser = argparse.ArgumentParser(description="AGORA causal Graph-RAG pipeline")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run example_usage() (builds/loads graph and sample queries; can be slow)",
    )
    args = parser.parse_args()

    print(
        """
USAGE:
------
1. Set metadata_csv, segment_csv, plaintext_dir on UltraConfig (or pass UltraConfig())
2. From Python: create AgoraCausalRAG(config), initialize, build_graph or load_existing_graph
3. Run with --demo to execute the bundled example (heavy).

EXAMPLE:
--------
# Create system
rag = AgoraCausalRAG(config)

# Build graph (first time)
rag.initialize(load_llm=False)  # Set True to use Mistral (needs llama-cpp-python)
rag.build_graph()

# Or load existing graph
# rag.initialize(load_llm=False)
# rag.load_existing_graph()

# Query
rag.setup_query_system()
result = rag.query("Why does U.S. law require AI evaluation?")

# Get stats
rag.get_graph_stats()
"""
    )

    if args.demo:
        example_usage()


if __name__ == "__main__":
    main()
