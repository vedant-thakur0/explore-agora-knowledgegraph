"""LLM wrapper, constrained reasoning, and query orchestration.

The local Mistral backend (``MistralWrapper``) is preserved exactly as in the monolith,
but exposed behind a minimal :class:`LLMProvider` protocol so an alternative backend
(e.g. an Anthropic-based provider) can be substituted later without touching the
reasoner. ``LLMProvider`` is a structural ``typing.Protocol``: ``MistralWrapper`` satisfies
it by virtue of its ``generate(...)`` method, so no change to the wrapper is required.

``ConstrainedReasoner`` reasons over retrieved causal paths + segments, constrained to the
supplied evidence. ``QueryOrchestrator`` wires parse → retrieve → expand → reason into an
end-to-end answer. Logic preserved from the monolith.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Protocol, Union, runtime_checkable

from .config import Config, UltraConfig
from .prompts import build_constrained_prompt
from .retrieval import EnhancedCausalRetriever, QueryParser
from .schema import CausalPath, NodeType, QueryResult


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal text-completion provider interface.

    Any object with a compatible ``generate`` method is a valid provider. This is the seam
    for swapping the local Mistral backend for another (e.g. Anthropic) without changing
    ``ConstrainedReasoner``. Kept deliberately minimal — no speculative methods.
    """

    def generate(self, prompt: str, max_tokens: int = ..., temperature: float = ...) -> str:
        ...


class MistralWrapper:
    """Wrapper for Mistral 7B quantized model (requires llama-cpp-python and huggingface_hub)."""

    def __init__(self, config: Union[Config, UltraConfig]):
        self.config = config
        self.llm = None
        self.model_path = None

    def download_model(self):
        """Download Mistral model from HuggingFace"""
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                "Install huggingface_hub to download the GGUF model: pip install huggingface_hub"
            ) from e

        print("\nDownloading Mistral 7B quantized model...")
        print("This may take a few minutes...")

        self.model_path = hf_hub_download(
            repo_id=self.config.mistral_model_repo,
            filename=self.config.mistral_model_file,
        )

        print(f"Model downloaded to: {self.model_path}")

    def load_model(self):
        """Load Mistral model"""

        if not self.model_path:
            self.download_model()

        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise ImportError(
                "Install llama-cpp-python for local inference: pip install llama-cpp-python"
            ) from e

        print("\nLoading Mistral model...")

        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=self.config.llm_context_length,
            n_gpu_layers=-1,
            verbose=False,
        )

        print("Mistral model loaded")

    def generate(self, prompt: str, max_tokens: int = None, temperature: float = None) -> str:
        """Generate completion from prompt"""

        if not self.llm:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        response = self.llm(
            prompt,
            max_tokens=max_tokens or self.config.llm_max_tokens,
            temperature=temperature or self.config.llm_temperature,
            stop=["</s>", "Human:", "User:"]
        )

        return response['choices'][0]['text'].strip()


class ConstrainedReasoner:
    """LLM reasoning constrained by graph paths"""

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def reason_over_paths(self,
                          query: str,
                          paths: List[CausalPath],
                          segments: List[Dict]) -> QueryResult:
        """Generate answer using only provided graph paths"""

        prompt = self._build_constrained_prompt(query, paths, segments)
        response_text = self.llm.generate(prompt, max_tokens=1024, temperature=0.1)
        result = self._parse_response(response_text, paths, segments)

        return result

    def _build_constrained_prompt(self,
                                   query: str,
                                   paths: List[CausalPath],
                                   segments: List[Dict]) -> str:
        """Build prompt with graph evidence (delegates to agora_kg.prompts)."""
        return build_constrained_prompt(query, paths, segments)

    def _parse_response(self,
                       response_text: str,
                       paths: List[CausalPath],
                       segments: List[Dict]) -> QueryResult:
        """Parse LLM response into QueryResult"""

        try:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
            else:
                parsed = {
                    'answer': response_text,
                    'causal_reasoning': '',
                    'confidence': 0.5,
                    'sources_used': []
                }

            causal_chains = [path.to_chain() for path in paths[:3]]

            sources = []
            for seg_num in parsed.get('sources_used', []):
                if 0 < seg_num <= len(segments):
                    seg = segments[seg_num - 1]
                    sources.append({
                        'document': seg['document'],
                        'segment_id': seg['segment_id'],
                        'quote': seg['text'][:200] + '...'
                    })

            return QueryResult(
                answer=parsed.get('answer', response_text),
                causal_chains=causal_chains,
                sources=sources,
                confidence=parsed.get('confidence', 0.5)
            )

        except Exception as e:
            print(f"Error parsing response: {e}")

            return QueryResult(
                answer=response_text,
                causal_chains=[path.to_chain() for path in paths[:3]],
                sources=[{
                    'document': seg['document'],
                    'segment_id': seg['segment_id'],
                    'quote': seg['text'][:200]
                } for seg in segments[:3]],
                confidence=0.5
            )


class QueryOrchestrator:
    """Orchestrate entire query pipeline"""

    def __init__(
        self,
        graph_retriever: EnhancedCausalRetriever,
        reasoner: Optional[ConstrainedReasoner],
        query_parser: QueryParser,
    ):
        self.retriever = graph_retriever
        self.reasoner = reasoner
        self.parser = query_parser

    def answer_query(self, query: str) -> QueryResult:
        """End-to-end query answering"""

        print(f"\n{'='*70}")
        print(f"QUERY: {query}")
        print(f"{'='*70}\n")

        print("1. Parsing query...")
        parsed = self.parser.parse(query)
        print(f"   Intent: {parsed['intent']}")
        print(f"   Entities: {parsed['entities']}")

        print("\n2. Finding relevant nodes in graph...")
        seed_nodes = self.retriever.find_relevant_nodes(parsed)
        print(f"   Found {len(seed_nodes)} relevant nodes")

        if not seed_nodes:
            return QueryResult(
                answer="I could not find relevant information in the graph for this query.",
                causal_chains=[],
                sources=[],
                confidence=0.0
            )

        print("\n3. Expanding causal paths...")
        paths = self.retriever.expand_causal_paths(seed_nodes, max_hops=4)
        print(f"   Found {len(paths)} causal paths")

        paths = self.retriever.rank_paths(paths)

        print("\n4. Retrieving segment texts...")
        segment_ids = []
        for path in paths[:10]:
            for node in path.nodes:
                if node.type == NodeType.SEGMENT:
                    segment_ids.append(node.id)

        segments = self.retriever.retrieve_segment_text(list(set(segment_ids)))
        print(f"   Retrieved {len(segments)} segments")

        print("\n5. Generating answer with LLM...")
        if self.reasoner is not None:
            result = self.reasoner.reason_over_paths(query, paths[:5], segments)
        else:
            causal_chains = [path.to_chain() for path in paths[:3]]
            result = QueryResult(
                answer=(
                    "LLM not loaded; showing retrieved segment excerpts only.\n\n"
                    + "\n\n".join(
                        f"[{s['document']}] {s['text'][:800]}"
                        for s in segments[:5]
                    )
                ),
                causal_chains=causal_chains,
                sources=[
                    {
                        "document": s["document"],
                        "segment_id": s["segment_id"],
                        "quote": (s["text"][:200] + "..." if len(s["text"]) > 200 else s["text"]),
                    }
                    for s in segments[:10]
                ],
                confidence=0.35,
            )

        print(f"\n{'='*70}")
        print("ANSWER GENERATED")
        print(f"{'='*70}")

        return result
