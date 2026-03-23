"""Lightweight semantic encoder based on token normalization and subword features."""

from __future__ import annotations

import re
from collections import Counter
from math import sqrt

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}

CANONICAL_CONCEPTS = {
    "recruitment": {"recruitment", "recruiting", "hiring", "candidate", "candidates", "applicant", "talent"},
    "search": {"search", "retrieval", "lookup", "discovery", "find"},
    "llm": {"llm", "gpt", "language", "model", "models", "rag"},
    "vector": {"vector", "embedding", "embeddings", "index"},
    "fraud": {"fraud", "abuse", "anomaly", "anomalies", "risk"},
    "support": {"support", "service", "helpdesk", "ticket"},
    "analytics": {"analytics", "analysis", "insights", "dashboard"},
}


class LocalSemanticEncoder:
    """Encodes text into a sparse semantic vector."""

    def __init__(self) -> None:
        self.lookup = {
            synonym: concept
            for concept, synonyms in CANONICAL_CONCEPTS.items()
            for synonym in synonyms
        }

    def normalize(self, text: str) -> str:
        lowered = text.lower()
        cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
        return re.sub(r"\s+", " ", cleaned).strip()

    def tokenize(self, text: str) -> list[str]:
        return [token for token in self.normalize(text).split() if token and token not in STOPWORDS]

    def expand_terms(self, text: str) -> list[str]:
        expanded: list[str] = []
        for token in self.tokenize(text):
            expanded.append(self.lookup.get(token, token))
        return expanded

    def encode(self, text: str) -> Counter[str]:
        vector: Counter[str] = Counter()
        expanded_terms = self.expand_terms(text)
        for term in expanded_terms:
            vector[f"tok:{term}"] += 1.0
            if len(term) >= 4:
                for start in range(0, len(term) - 2):
                    trigram = term[start : start + 3]
                    vector[f"tri:{trigram}"] += 0.25
        return vector


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    shared = left.keys() & right.keys()
    numerator = sum(left[key] * right[key] for key in shared)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)

