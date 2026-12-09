"""Embedders. `hashing` is dependency-free (feature hashing of unigrams+bigrams) so everything
runs offline; `sentence-transformers` gives real semantic vectors (pip install -e .[semantic])."""
from __future__ import annotations

import hashlib
import math
from itertools import pairwise
from typing import Protocol

from .config import Settings, get_settings
from .text import tokenize


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 768):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in pairwise(toks)]
        v = [0.0] * self.dim
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0  # signed hashing reduces collisions bias
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install 'agentforge[semantic]' to use EMBEDDER=sentence-transformers") from e
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        return self.model.encode(texts, normalize_embeddings=True).tolist()


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embedder == "sentence-transformers":
        return SentenceTransformerEmbedder(s.st_model)
    return HashingEmbedder()


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
