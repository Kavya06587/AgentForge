"""Okapi BM25 implemented from scratch (sparse / keyword retrieval)."""
from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


class BM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in corpus]
        self.avgdl = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        self.tf = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: str, idx: int) -> float:
        tf, dl, s = self.tf[idx], len(self.docs[idx]), 0.0
        for t in tokenize(query):
            if t in tf:
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def scores(self, query: str, allowed: set[int] | None = None) -> dict[int, float]:
        idxs = allowed if allowed is not None else range(len(self.docs))
        return {i: s for i in idxs if (s := self.score(query, i)) > 0}
