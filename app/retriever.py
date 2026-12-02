"""A small BM25 retriever in pure Python.

BM25 is used instead of a vector store on purpose: it needs no model download,
no API key and no extra dependency, and for a few hundred chunks of keyword-rich
policy text it is a strong baseline. The index is rebuilt whenever a document
is added, which is cheap at this corpus size and keeps the code simple.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    """One ranked chunk: its position in the corpus and its BM25 score."""

    index: int
    score: float


class BM25Index:
    """Okapi BM25 with the usual k1/b parameters."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[list[str]] = []
        self._doc_freq: Counter[str] = Counter()
        self._avg_len: float = 0.0

    def build(self, docs: list[list[str]]) -> None:
        self._docs = docs
        self._doc_freq = Counter()
        for tokens in docs:
            for term in set(tokens):
                self._doc_freq[term] += 1
        total = sum(len(tokens) for tokens in docs)
        self._avg_len = total / len(docs) if docs else 0.0

    def idf(self, term: str) -> float:
        n = len(self._docs)
        df = self._doc_freq.get(term, 0)
        # The +1 inside the log keeps the score non-negative for terms that
        # appear in every document.
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query_tokens: list[str], k: int = 4) -> list[Hit]:
        if not self._docs or not query_tokens:
            return []
        scored: list[Hit] = []
        for i, tokens in enumerate(self._docs):
            if not tokens:
                continue
            term_freq = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for term in query_tokens:
                freq = term_freq.get(term, 0)
                if not freq:
                    continue
                norm = self.k1 * (1 - self.b + self.b * length / self._avg_len)
                score += self.idf(term) * (freq * (self.k1 + 1)) / (freq + norm)
            if score > 0:
                scored.append(Hit(index=i, score=round(score, 4)))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:k]
