"""System configuration for the AGORA Causal Graph-RAG package.

The monolith defined two near-identical dataclasses, ``Config`` and ``UltraConfig``,
but only ever instantiated ``UltraConfig`` (a strict superset of ``Config``). They are
collapsed here into a single ``Config`` dataclass holding the full ``UltraConfig`` field
set; ``UltraConfig`` is kept as a backwards-compatible alias.

Data paths follow the re-rooted AGORA repo convention: the corpus lives at the repo-root
``data/`` directory (``data/documents.csv``, ``data/segments.csv``, ``data/fulltext/``),
mirroring ``pipeline/config.py``'s repo-relative path constants. Resolution order:

1. ``AGORA_DATA_DIR`` env var — points directly at the data directory; or
2. ``AGORA_REPO_ROOT`` env var — the AGORA repo root, whose ``data/`` is used; or
3. the AGORA repo root inferred as the parent of this package's directory.

Override anything by constructing ``Config`` with explicit paths or via
:func:`default_config`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

# Directory containing the installed package (kept for parity with the monolith's
# ``_AGORA_MODULE_ROOT``, in case relative graph-output paths are desired).
_PACKAGE_ROOT = Path(__file__).resolve().parent


def _resolve_data_dir() -> Path:
    """Resolve the AGORA data directory per the re-rooted repo convention."""
    explicit = os.environ.get("AGORA_DATA_DIR")
    if explicit:
        return Path(explicit)
    repo_root = Path(os.environ.get("AGORA_REPO_ROOT", str(_PACKAGE_ROOT.parent)))
    return repo_root / "data"


# Repo-relative AGORA data directory (``<repo>/data`` with ``data/fulltext/`` inside).
_DEFAULT_DATA_DIR = _resolve_data_dir()


@dataclass
class Config:
    """System configuration (collapsed Config + UltraConfig)."""

    metadata_csv: str = "agora/documents.csv"
    segment_csv: str = "agora/segments.csv"
    plaintext_dir: str = "agora/fulltext/"

    # Graph storage
    use_neo4j: bool = False
    graph_pickle_path: str = "agora_graph.pkl"
    graph_json_path: str = "agora_graph.json"

    # LLM Configuration
    mistral_model_repo: str = "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
    mistral_model_file: str = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
    llm_context_length: int = 8192
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Extraction thresholds
    min_confidence: float = 0.6
    max_hops: int = 4

    operative_patterns: List[str] = field(default_factory=lambda: [
        r'\bshall\b',
        r'\bmust\b',
        r'\brequire[sd]?\b',
        r'\bobligate[sd]?\b',
        r'\bdirect[sd]?\b',
        r'\bmay\b',
        r'\bprohibit[ed]?\b'
    ])

    # Legacy single column with pipe/comma-separated apps; if missing, wide "Applications: …" booleans are used
    applications_col: str = "Application"
    authority_col: str = "Authority"        # column name in documents CSV
    top_p_topics: int = 5   # how many themes to retrieve in stage 1


# Backwards-compatible alias: the monolith referenced both names.
UltraConfig = Config


def default_config() -> Config:
    """Build a Config with paths pointed at the AGORA dataset.

    Mirrors the monolith's module-level ``config = UltraConfig(...)`` singleton, but
    resolves data paths against the re-rooted repo's ``data/`` directory (see
    :func:`_resolve_data_dir`: ``AGORA_DATA_DIR`` / ``AGORA_REPO_ROOT`` env vars, else the
    repo root inferred from this package's location).
    """
    return Config(
        metadata_csv=str(_DEFAULT_DATA_DIR / "documents.csv"),
        segment_csv=str(_DEFAULT_DATA_DIR / "segments.csv"),
        plaintext_dir=str(_DEFAULT_DATA_DIR / "fulltext") + os.sep,
        graph_pickle_path=str(_PACKAGE_ROOT.parent / "agora_graph.pkl"),
        graph_json_path=str(_PACKAGE_ROOT.parent / "agora_graph.json"),
    )


# Module-level singleton, mirroring the monolith's ``config`` global.
config = default_config()
