"""Prompt templates for the AGORA Causal Graph-RAG package.

Single home for the prompt text used across the package. Each builder reproduces the
exact prompt the monolith assembled inline; the call sites
(:meth:`agora_kg.llm.ConstrainedReasoner._build_constrained_prompt` and
:meth:`agora_kg.extraction.LegalTripleExtractor.extract_triples_llm`) now delegate here so
prompt wording lives in one place.
"""

from __future__ import annotations

from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from .schema import CausalPath


def build_legal_triple_prompt(text: str) -> str:
    """Prompt for LLM legal-triple extraction (Actor/Action/Object/modality/purpose)."""
    return f"""Extract legal obligations from this text. Return ONLY a JSON array.

Text: "{text}"

Extract:
- actor: who has the duty/right
- action: what they must/may do
- object: what it applies to
- modality: shall/must/may
- purpose: why (if stated)

Return format:
[{{"actor": "...", "action": "...", "object": "...", "modality": "...", "purpose": "..."}}]

JSON:"""


def build_constrained_prompt(query: str,
                             paths: "List[CausalPath]",
                             segments: List[Dict]) -> str:
    """Prompt for constrained reasoning over retrieved causal paths + source segments."""
    prompt = f"""<s>[INST] You are a legal AI assistant analyzing AI governance documents.

CRITICAL CONSTRAINT: You may ONLY answer using the supplied graph paths and segment text below.

USER QUERY:
{query}

CAUSAL GRAPH PATHS:
"""

    for i, path in enumerate(paths[:5], 1):
        prompt += f"\nPath {i} (confidence: {path.confidence:.2f}):\n"
        chain = path.to_chain()
        for step in chain:
            prompt += f"  → {step}\n"

    prompt += "\n\nSOURCE SEGMENTS:\n"

    for i, seg in enumerate(segments[:10], 1):
        prompt += f"\n[Segment {i}] Document: {seg['document']}\n"
        prompt += f"Text: {seg['text'][:500]}...\n"

    prompt += f"""

INSTRUCTIONS:
1. Answer using ONLY the information in the paths and segments above
2. Cite specific segments by number [Segment X]
3. If the paths don't contain enough information, say so explicitly
4. Explain the causal chain
5. Format as JSON:

{{
  "answer": "Your answer with [Segment X] citations",
  "causal_reasoning": "Explain the causal chain",
  "confidence": 0.0-1.0,
  "sources_used": [list of segment numbers]
}}

[/INST]

JSON Response:
"""

    return prompt
