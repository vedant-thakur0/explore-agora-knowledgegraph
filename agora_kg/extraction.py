"""Causal extraction engine.

Detects operative legal language, extracts Actor → Action → Object legal triples
(rule-based via spaCy dependency parsing, with an optional LLM path), and links risk
factors to mitigation strategies. Logic preserved from the monolith's
``OperativeLanguageDetector``, ``LegalTripleExtractor`` and ``StrategyRiskLinker``.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Tuple, Union

import spacy

from .config import Config, UltraConfig
from .prompts import build_legal_triple_prompt
from .schema import LegalTriple


class OperativeLanguageDetector:
    """Detect operative vs non-operative legal language"""

    def __init__(self, config: Union[Config, UltraConfig]):
        self.config = config
        self.patterns = {
            'mandatory': re.compile(r'\b(shall|must|require[sd]?|obligate[sd]?|direct[sd]?)\b', re.IGNORECASE),
            'discretionary': re.compile(r'\bmay\b', re.IGNORECASE),
            'prohibitive': re.compile(r'\b(prohibit[ed]?|shall not|must not)\b', re.IGNORECASE),
        }

    def is_operative(self, text: str) -> Tuple[bool, str, float]:
        """Check if text contains operative language"""
        text_lower = text.lower()

        if self.patterns['mandatory'].search(text):
            return True, 'mandatory', 0.9

        if self.patterns['discretionary'].search(text):
            return True, 'discretionary', 0.85

        if self.patterns['prohibitive'].search(text):
            return True, 'prohibitive', 0.9

        return False, 'none', 0.0

    def extract_modality_phrases(self, text: str) -> List[Dict]:
        """Extract all modality phrases with context"""
        phrases = []

        for modality_type, pattern in self.patterns.items():
            for match in pattern.finditer(text):
                start, end = match.span()
                context_start = max(0, start - 50)
                context_end = min(len(text), end + 50)

                phrases.append({
                    'modality': modality_type,
                    'phrase': match.group(0),
                    'position': start,
                    'context': text[context_start:context_end]
                })

        return phrases


class LegalTripleExtractor:
    """Extract Actor → Action → Object triples using rules + LLM"""

    def __init__(self, config: Union[Config, UltraConfig], llm=None):
        self.config = config
        self.llm = llm
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except:
            print("Spacy model not loaded")
            self.nlp = None
        self.operative_detector = OperativeLanguageDetector(config)

    def extract_triples_rule_based(self, text: str, segment_id: str) -> List[LegalTriple]:
        """Rule-based extraction using dependency parsing"""

        is_op, modality, conf = self.operative_detector.is_operative(text)
        if not is_op or not self.nlp:
            return []

        doc = self.nlp(text)
        triples = []

        for token in doc:
            if token.pos_ == 'VERB' and token.dep_ in ['ROOT', 'ccomp', 'xcomp']:
                actor = None
                for child in token.children:
                    if child.dep_ in ['nsubj', 'nsubjpass']:
                        actor = self._extract_noun_phrase(child)
                        break

                obj = None
                for child in token.children:
                    if child.dep_ in ['dobj', 'pobj', 'attr']:
                        obj = self._extract_noun_phrase(child)
                        break

                action = token.lemma_

                if actor and action:
                    triples.append(LegalTriple(
                        actor=actor,
                        action=action,
                        object=obj or "unspecified",
                        modality=modality,
                        segment_id=segment_id,
                        confidence=conf * 0.7
                    ))

        return triples

    def extract_triples_llm(self, text: str, segment_id: str) -> List[LegalTriple]:
        """LLM-based extraction for complex cases"""

        if not self.llm:
            return []

        is_op, modality, _ = self.operative_detector.is_operative(text)
        if not is_op:
            return []

        prompt = build_legal_triple_prompt(text)

        try:
            response = self.llm(
                prompt,
                max_tokens=512,
                temperature=0.1,
                stop=["Text:", "\n\n"]
            )

            result_text = response['choices'][0]['text'].strip()
            result_text = re.sub(r'^```json\s*|\s*```$', '', result_text)

            parsed = json.loads(result_text)

            triples = []
            for item in parsed:
                triples.append(LegalTriple(
                    actor=item.get('actor', ''),
                    action=item.get('action', ''),
                    object=item.get('object', ''),
                    modality=item.get('modality', modality),
                    purpose=item.get('purpose'),
                    segment_id=segment_id,
                    confidence=0.85
                ))

            return triples

        except Exception as e:
            print(f"LLM extraction failed: {e}")
            return []

    def extract_triples(self, text: str, segment_id: str, use_llm: bool = True) -> List[LegalTriple]:
        """Extract triples using hybrid approach"""

        rule_triples = self.extract_triples_rule_based(text, segment_id)

        if not rule_triples and use_llm and self.llm:
            return self.extract_triples_llm(text, segment_id)

        return rule_triples

    def _extract_noun_phrase(self, token) -> str:
        """Extract full noun phrase from dependency token"""
        phrase_tokens = [token]

        for child in token.children:
            if child.dep_ in ['compound', 'amod', 'det', 'poss', 'prep', 'pobj']:
                phrase_tokens.append(child)
                phrase_tokens.extend(list(child.subtree))

        phrase_tokens = sorted(set(phrase_tokens), key=lambda t: t.i)
        return ' '.join([t.text for t in phrase_tokens])


class StrategyRiskLinker:
    """Link strategies to risk factors based on tags"""

    def __init__(self):
        self.risk_strategy_map = {
            'Bias': ['Evaluation', 'Disclosure', 'Impact assessment'],
            'Privacy': ['Input controls: Data use', 'Disclosure', 'Evaluation'],
            'Security': ['Evaluation: Adversarial testing', 'Input controls', 'Disclosure'],
            'Safety': ['Evaluation', 'Performance requirements', 'Licensing'],
            'Transparency': ['Disclosure', 'Disclosure: In deployment'],
            'Reliability': ['Evaluation', 'Post-market monitoring'],
            'Interpretability and explainability': ['Disclosure', 'Evaluation'],
        }

    def create_links(self, document_tags: Dict) -> List[Tuple[str, str, float]]:
        """Create risk → strategy links"""
        links = []

        risk_factors = document_tags.get('risk_factors', [])
        strategies = document_tags.get('strategies', [])

        for risk in risk_factors:
            for strategy in strategies:
                if self._is_strategy_for_risk(risk, strategy):
                    links.append((risk, strategy, 0.9))

        for risk in risk_factors:
            if risk in self.risk_strategy_map:
                for expected_strategy in self.risk_strategy_map[risk]:
                    if expected_strategy in strategies:
                        links.append((risk, expected_strategy, 0.7))

        return links

    def _is_strategy_for_risk(self, risk: str, strategy: str) -> bool:
        """Check if strategy addresses risk"""
        risk_keywords = risk.lower().split()
        strategy_keywords = strategy.lower().split()
        overlap = set(risk_keywords) & set(strategy_keywords)
        return len(overlap) > 0
