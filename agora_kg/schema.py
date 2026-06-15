"""Data models and schema for the AGORA Causal Graph-RAG package.

This is the project's distinct *causal / legal-triple* graph ontology — intentionally
separate from the taxonomic/cosponsor graph produced by the main AGORA ``pipeline/``
package. The node/edge types and dataclasses are preserved verbatim from the monolith.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional


class NodeType(Enum):
    """Graph node types"""
    DOCUMENT = "Document"
    SECTION = "Section"
    SEGMENT = "Segment"
    ACTOR = "Actor"
    ACTION = "Action"
    OBJECT = "Object"
    RISK_FACTOR = "RiskFactor"
    STRATEGY = "Strategy"
    APPLICATION_DOMAIN = "ApplicationDomain"
    ENFORCEMENT = "Enforcement"
    # SCHEMA REDESIGN: Added new node types for bridging graph islands
    THEME = "Theme"
    AUTHORITY = "Authority"


class EdgeType(Enum):
    """Graph edge types (directed, typed)"""
    CONTAINS = "CONTAINS"
    IMPOSES_DUTY_ON = "IMPOSES_DUTY_ON" #Actor
    REQUIRES_ACTION = "REQUIRES_ACTION" #Action
    TARGETS = "TARGETS" #Object
    MITIGATED_BY = "MITIGATED_BY"
    IMPLEMENTED_VIA = "IMPLEMENTED_VIA"
    APPLIES_TO = "APPLIES_TO"
    ENFORCED_BY = "ENFORCED_BY"
    REFERENCES = "REFERENCES"
    SUBSECTION_OF = "SUBSECTION_OF"
    # SCHEMA REDESIGN: Added new edge types for bridging graph islands
    ADDRESSES = "ADDRESSES"         # Segment → RiskFactor
    IMPLEMENTS = "IMPLEMENTS"        # Segment → Strategy
    CROSS_REFERENCES = "CROSS_REFERENCES" # Segment → Segment
    CLASSIFIED_AS = "CLASSIFIED_AS"    # Segment → Theme
    SCOPED_TO = "SCOPED_TO"        # Document → Authority


@dataclass
class Node:
    """Base node representation"""
    id: str
    type: NodeType
    properties: Dict
    source: str  # csv | parsed | llm
    confidence: float
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self):
        return {
            'id': self.id,
            'type': self.type.value,
            'properties': self.properties,
            'source': self.source,
            'confidence': self.confidence,
            'created_at': self.created_at.isoformat()
        }

    @staticmethod
    def semantic_hash(content: str) -> str:
        """Generate semantic hash for deduplication"""
        normalized = re.sub(r'\s+', ' ', content.lower().strip())
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]


@dataclass
class Edge:
    """Base edge representation"""
    source_id: str
    target_id: str
    type: EdgeType
    justification_segment_id: Optional[str]
    extraction_method: str  # rule | llm
    confidence: float
    properties: Dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self):
        return {
            'source_id': self.source_id,
            'target_id': self.target_id,
            'type': self.type.value,
            'justification_segment_id': self.justification_segment_id,
            'extraction_method': self.extraction_method,
            'confidence': self.confidence,
            'properties': self.properties,
            'created_at': self.created_at.isoformat()
        }


@dataclass
class LegalTriple:
    """Extracted legal relationship: Actor → Action → Object"""
    actor: str
    action: str
    object: str
    modality: str  # shall | must | may
    deadline: Optional[str] = None
    purpose: Optional[str] = None
    segment_id: str = ""
    confidence: float = 0.0

    def to_dict(self):
        return {
            'actor': self.actor,
            'action': self.action,
            'object': self.object,
            'modality': self.modality,
            'deadline': self.deadline,
            'purpose': self.purpose,
            'segment_id': self.segment_id,
            'confidence': self.confidence
        }


@dataclass
class CausalPath:
    """Represents a causal chain through the graph"""
    nodes: List[Node]
    edges: List[Edge]
    confidence: float
    path_type: str  # descriptive | causal | enforcement

    def to_chain(self) -> List[str]:
        """Convert to readable causal chain"""
        chain = []
        for i, edge in enumerate(self.edges):
            source_type = self.nodes[i].type.value
            target_type = self.nodes[i+1].type.value
            edge_type = edge.type.value
            chain.append(f"{source_type} → {edge_type} → {target_type}")
        return chain


@dataclass
class QueryResult:
    """Structured query response"""
    answer: str
    causal_chains: List[List[str]]
    sources: List[Dict]
    confidence: float
    graph_data: Optional[Dict] = None

    def to_dict(self):
        return {
            'answer': self.answer,
            'causal_chains': self.causal_chains,
            'sources': self.sources,
            'confidence': self.confidence,
            'graph_data': self.graph_data
        }
