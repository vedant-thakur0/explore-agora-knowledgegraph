"""Result formatting.

Renders a :class:`~agora_kg.schema.QueryResult` as readable text or JSON. Logic preserved
from the monolith's ``ResultFormatter``.
"""

from __future__ import annotations

import json

from .schema import QueryResult


class ResultFormatter:
    """Format query results for display"""

    @staticmethod
    def format_result(result: QueryResult) -> str:
        """Format query result as readable text"""

        output = "\n" + "="*70 + "\n"
        output += "ANSWER\n"
        output += "="*70 + "\n\n"

        output += result.answer + "\n\n"

        output += "="*70 + "\n"
        output += "CAUSAL CHAINS\n"
        output += "="*70 + "\n\n"

        for i, chain in enumerate(result.causal_chains, 1):
            output += f"Chain {i}:\n"
            for step in chain:
                output += f"  {step}\n"
            output += "\n"

        output += "="*70 + "\n"
        output += "SOURCES\n"
        output += "="*70 + "\n\n"

        for i, source in enumerate(result.sources, 1):
            output += f"[{i}] Document: {source['document']}\n"
            output += f"    Segment: {source['segment_id']}\n"
            output += f"    Quote: {source['quote']}\n\n"

        output += "="*70 + "\n"
        output += f"Confidence: {result.confidence:.2f}\n"
        output += "="*70 + "\n"

        return output

    @staticmethod
    def format_as_json(result: QueryResult, pretty: bool = True) -> str:
        """Format as JSON"""

        result_dict = result.to_dict()

        if pretty:
            return json.dumps(result_dict, indent=2)
        else:
            return json.dumps(result_dict)
