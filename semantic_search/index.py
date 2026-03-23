"""Hybrid semantic search index."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .embedder import LocalSemanticEncoder, cosine_similarity


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    title: str
    score: float
    semantic_score: float
    lexical_score: float
    snippet: str


def load_documents(path: str) -> list[Document]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Document(
            doc_id=item["id"],
            title=item["title"],
            text=item["text"],
            metadata=item.get("metadata", {}),
        )
        for item in payload
    ]


class SemanticSearchIndex:
    """A simple hybrid search index over in-memory documents."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.encoder = LocalSemanticEncoder()
        self.doc_vectors = {doc.doc_id: self.encoder.encode(f"{doc.title} {doc.text}") for doc in documents}
        self.doc_terms = {
            doc.doc_id: Counter(self.encoder.expand_terms(f"{doc.title} {doc.text}"))
            for doc in documents
        }
        self.document_frequency = self._compute_document_frequency()
        self.average_length = sum(sum(terms.values()) for terms in self.doc_terms.values()) / max(len(documents), 1)

    def _compute_document_frequency(self) -> Counter[str]:
        df: Counter[str] = Counter()
        for terms in self.doc_terms.values():
            for term in terms.keys():
                df[term] += 1
        return df

    def _idf(self, term: str) -> float:
        total_documents = len(self.documents)
        frequency = self.document_frequency.get(term, 0)
        return math.log(1 + ((total_documents - frequency + 0.5) / (frequency + 0.5)))

    def _bm25(self, query_terms: list[str], doc_id: str, *, k1: float = 1.5, b: float = 0.75) -> float:
        doc_terms = self.doc_terms[doc_id]
        doc_length = sum(doc_terms.values())
        score = 0.0
        for term in query_terms:
            frequency = doc_terms.get(term, 0)
            if not frequency:
                continue
            idf = self._idf(term)
            numerator = frequency * (k1 + 1)
            denominator = frequency + k1 * (1 - b + b * (doc_length / max(self.average_length, 1)))
            score += idf * (numerator / denominator)
        return score

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        query_vector = self.encoder.encode(query)
        query_terms = self.encoder.expand_terms(query)
        bm25_scores = {doc.doc_id: self._bm25(query_terms, doc.doc_id) for doc in self.documents}
        max_bm25 = max(bm25_scores.values(), default=0.0)

        results: list[SearchResult] = []
        for doc in self.documents:
            semantic = cosine_similarity(query_vector, self.doc_vectors[doc.doc_id])
            lexical = bm25_scores[doc.doc_id] / max_bm25 if max_bm25 else 0.0
            query_concepts = set(query_terms)
            doc_concepts = set(self.doc_terms[doc.doc_id].keys())
            overlap = len(query_concepts & doc_concepts) / max(len(query_concepts), 1)
            final_score = (0.60 * semantic) + (0.25 * lexical) + (0.15 * overlap)
            snippet = doc.text[:140].strip()
            results.append(
                SearchResult(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    score=round(final_score, 3),
                    semantic_score=round(semantic, 3),
                    lexical_score=round(lexical, 3),
                    snippet=f"{snippet}..." if len(doc.text) > 140 else snippet,
                )
            )
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]

