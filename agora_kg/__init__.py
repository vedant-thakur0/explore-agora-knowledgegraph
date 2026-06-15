"""AGORA Causal Graph-RAG package.

A retrieval-augmented system that extracts legal obligations from AI-governance
documents, builds a typed causal knowledge graph (Actor → Action → Object and related
edges), and answers questions over it with sourced causal chains.

This package is a modular refactor of the original ``agora_causal_graph_rag.py``
monolith. Importing it has no side effects (unlike the monolith, which printed at import
time). The causal graph ontology is intentionally distinct from the taxonomic/cosponsor
graph produced by the main AGORA ``pipeline/`` package.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .config import Config, UltraConfig, config, default_config
from .schema import (
    CausalPath,
    Edge,
    EdgeType,
    LegalTriple,
    Node,
    NodeType,
    QueryResult,
)

# Build-side classes live in modules with heavy third-party imports (spaCy, pandas,
# networkx). They are re-exported lazily so that ``import agora_kg`` and the lightweight
# config/schema surface remain importable even when those optional deps are absent.
_LAZY_EXPORTS = {
    "FastDocumentLoader": "agora_kg.ingestion",
    "SectionParser": "agora_kg.ingestion",
    "OperativeLanguageDetector": "agora_kg.extraction",
    "LegalTripleExtractor": "agora_kg.extraction",
    "StrategyRiskLinker": "agora_kg.extraction",
    "UltraGraphBuilder": "agora_kg.graph",
    "TopicIndex": "agora_kg.retrieval",
    "QueryParser": "agora_kg.retrieval",
    "EnhancedCausalRetriever": "agora_kg.retrieval",
    "LLMProvider": "agora_kg.llm",
    "MistralWrapper": "agora_kg.llm",
    "ConstrainedReasoner": "agora_kg.llm",
    "QueryOrchestrator": "agora_kg.llm",
    "GraphVisualizer": "agora_kg.visualization",
    "ResultFormatter": "agora_kg.formatting",
    "AgoraCausalRAG": "agora_kg.pipeline",
}

if TYPE_CHECKING:  # for type checkers / IDEs only
    from .extraction import (
        LegalTripleExtractor,
        OperativeLanguageDetector,
        StrategyRiskLinker,
    )
    from .graph import UltraGraphBuilder
    from .ingestion import FastDocumentLoader, SectionParser
    from .formatting import ResultFormatter
    from .llm import (
        ConstrainedReasoner,
        LLMProvider,
        MistralWrapper,
        QueryOrchestrator,
    )
    from .pipeline import AgoraCausalRAG
    from .retrieval import (
        EnhancedCausalRetriever,
        QueryParser,
        TopicIndex,
    )
    from .visualization import GraphVisualizer


def __getattr__(name: str):
    """PEP 562 lazy attribute access for the build-side re-exports."""
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'agora_kg' has no attribute {name!r}")
    module = importlib.import_module(module_path)
    return getattr(module, name)


__all__ = [
    "Config",
    "UltraConfig",
    "config",
    "default_config",
    "NodeType",
    "EdgeType",
    "Node",
    "Edge",
    "LegalTriple",
    "CausalPath",
    "QueryResult",
    "FastDocumentLoader",
    "SectionParser",
    "OperativeLanguageDetector",
    "LegalTripleExtractor",
    "StrategyRiskLinker",
    "UltraGraphBuilder",
    "TopicIndex",
    "QueryParser",
    "EnhancedCausalRetriever",
    "LLMProvider",
    "MistralWrapper",
    "ConstrainedReasoner",
    "QueryOrchestrator",
    "GraphVisualizer",
    "ResultFormatter",
    "AgoraCausalRAG",
]
