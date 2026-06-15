# AGORA Causal Knowledge Graph

`agora_kg` builds a **typed causal knowledge graph** of the legal obligations embedded in
AI-governance documents. From the AGORA corpus it extracts who must do what to whom
(Actor → Action → Object), links those obligations to the risks they address and the
strategies that mitigate them, and connects everything back to source documents,
authorities, and themes.

The primary purpose of this repository is to **generate that knowledge graph**. A
retrieval/RAG layer that answers questions over the graph is included but is a separate,
secondary workstream.

## The graph

A directed, typed multigraph (`networkx.MultiDiGraph`). Every node and edge carries
provenance — a `source` (`csv` / `parsed` / `llm`), a `confidence`, and, for obligation
edges, the `justification_segment_id` that supports it.

### Node types

| Node | Represents |
|------|------------|
| `Document` | An AGORA governance document (bill, regulation, framework) |
| `Section` / `Segment` | Structural divisions of a document; segments are the annotated units |
| `Actor` | A party an obligation falls on (e.g. an agency, a developer) |
| `Action` | What the actor must/may do (carries `modality`: shall/must/may, and any `deadline`) |
| `Object` | What the action applies to |
| `RiskFactor` | A risk a segment addresses (Bias, Privacy, Security, Safety, …) |
| `Strategy` | A mitigation approach (Evaluation, Disclosure, Monitoring, …) |
| `Theme` | An application domain a segment is classified under |
| `Authority` | The body that issued a document |
| `ApplicationDomain`, `Enforcement` | Auxiliary classification / enforcement nodes |

### Edge types

| Edge | From → To | Meaning |
|------|-----------|---------|
| `CONTAINS` | Document → Section/Segment | structural containment |
| `IMPOSES_DUTY_ON` | Segment → Actor | the segment places a duty on an actor |
| `REQUIRES_ACTION` | Segment → Action | the duty requires an action |
| `TARGETS` | Action → Object | the action acts on an object |
| `ADDRESSES` | Segment → RiskFactor | the segment addresses a risk |
| `IMPLEMENTS` | Segment → Strategy | the segment implements a mitigation strategy |
| `MITIGATED_BY` | RiskFactor → Strategy | document-level risk→strategy link |
| `CLASSIFIED_AS` | Segment → Theme | topic classification |
| `CROSS_REFERENCES` | Segment ↔ Segment | segments across documents sharing a theme |
| `SCOPED_TO` | Document → Authority | issuing authority |
| `SUBSECTION_OF`, `APPLIES_TO`, `ENFORCED_BY`, `REFERENCES` | — | additional structural / scope edges |

The `Theme`, `Authority`, `ADDRESSES`, `IMPLEMENTS`, `CROSS_REFERENCES`, `CLASSIFIED_AS`,
and `SCOPED_TO` types exist specifically to **bridge graph islands** — without them, the
per-document obligation subgraphs would not connect to one another.

## How the graph is built

A two-pass construction (`UltraGraphBuilder`):

1. **Ingestion** (`FastDocumentLoader`, `SectionParser`) — align `documents.csv`,
   `segments.csv`, and `fulltext/` into a unified document registry; parse plaintext into
   hierarchical sections.
2. **Extraction** (`OperativeLanguageDetector`, `LegalTripleExtractor`, `StrategyRiskLinker`)
   — detect operative legal language (shall/must/may/prohibit), extract Actor → Action →
   Object triples via spaCy dependency parsing (with an optional LLM path), and link risks
   to strategies.
3. **Pass 1** — add Document/Section/Segment nodes and the obligation triples extracted
   from each operative segment.
4. **Pass 2** — add the bridge edges (authority, segment-level risk/strategy/theme links)
   and, finally, cross-reference edges between segments that share a theme across
   documents.

Node deduplication is by a semantic hash of type + name/text, so the same actor or
strategy mentioned in many places collapses to one node.

## Quick start

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

```python
from agora_kg import AgoraCausalRAG, config

rag = AgoraCausalRAG(config)
rag.initialize(load_llm=False)   # rule-based extraction; no LLM required to build
rag.build_graph()                # → agora_graph.pkl + agora_graph.json
rag.get_graph_stats()            # node/edge counts by type
```

This writes the graph to `agora_graph.pkl` (the live `MultiDiGraph`) and
`agora_graph.json` (`networkx.node_link_data`). Reload a prior build with
`rag.load_existing_graph()`.

## Data inputs

The corpus is read from the repo's `data/` directory, following `pipeline/config.py`'s
repo-relative convention. The data directory resolves to `<repo-root>/data` by default;
override with the `AGORA_DATA_DIR` env var (the data dir directly), `AGORA_REPO_ROOT` (its
`data/` is used), or by constructing `Config(...)` with explicit paths.

| File | Key columns | Notes |
|------|-------------|-------|
| `documents.csv` | `AGORA ID`, `Official name`, `Casual name`, `Authority`, `Short summary`, `Long summary` | Header carries a UTF-8 BOM; taxonomy columns prefixed `Applications:/Harms:/Incentives:/Risk factors:/Strategies:` |
| `segments.csv` | `Document ID` (FK → `documents.AGORA ID`), `Segment position`, `Text`, `Tags`, `Summary`, `Non-operative` | Same taxonomy-column prefixes; some headers contain embedded newlines/commas |
| `fulltext/<id>.txt` | — | Plaintext per document, matched by AGORA ID |

Only segments tagged with at least one application domain are ingested; segments flagged
`Non-operative` are skipped during graph construction.

## Retrieval (secondary)

A topic-first RAG layer queries the built graph: `TopicIndex` narrows candidate segments
by theme, `EnhancedCausalRetriever` scores nodes and expands causal paths, and
`ConstrainedReasoner` (optional, local Mistral via `llama-cpp-python`) answers strictly
from the retrieved paths and segments, citing source segments. Results can be rendered to
interactive HTML or exported as JSON (`GraphVisualizer`).

```python
rag.setup_query_system()
result = rag.query("What risk factors justify mandatory AI disclosure?")
```

Without a local LLM, queries return ranked causal paths and retrieved segment excerpts
instead of a synthesised answer.

## Package layout

```
agora_kg/
  config.py          # path constants, LLM settings, thresholds; `config` singleton
  schema.py          # NodeType/EdgeType + Node/Edge/LegalTriple/CausalPath/QueryResult
  ingestion.py       # FastDocumentLoader, SectionParser
  extraction.py      # OperativeLanguageDetector, LegalTripleExtractor, StrategyRiskLinker
  graph.py           # UltraGraphBuilder — two-pass build + pickle/JSON persistence
  retrieval.py       # TopicIndex, QueryParser, EnhancedCausalRetriever
  llm.py             # LLMProvider, MistralWrapper, ConstrainedReasoner, QueryOrchestrator
  prompts.py         # prompt builders
  visualization.py   # GraphVisualizer (PyVis HTML + d3 JSON export)
  formatting.py      # ResultFormatter (text / JSON)
  pipeline.py        # AgoraCausalRAG — end-to-end orchestrator
  cli.py             # `python -m agora_kg --demo`
```

Local LLM reasoning is optional: `pip install llama-cpp-python huggingface_hub`, then pass
`rag.initialize(load_llm=True)`.

Contributors: 
Tri Vo, Sarah Mohapatra, Nakshatra Tondepu

Refactor:
Vedant Thakur# explore-agora-knowledgegraph
