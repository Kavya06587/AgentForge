"""Hybrid retrieval: BM25 + dense vectors fused with Reciprocal Rank Fusion, RBAC-filtered
BEFORE scoring (so restricted text can never leak into candidates, prompts or logs),
followed by a reranker."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from .bm25 import BM25
from .config import ROLE_CLEARANCE, Settings, get_settings
from .embeddings import Embedder, cosine, get_embedder
from .ingest import Chunk, load_directory
from .text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float
    sources: dict


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def lexical_rerank(query: str, chunk: Chunk) -> float:
    """Cheap cross-feature reranker: query-term coverage + phrase/title/section boosts.
    Swap for a cross-encoder (bge-reranker) in production; the interface is the same."""
    q = tokenize(query)
    if not q:
        return 0.0
    body = set(tokenize(chunk.text))
    coverage = sum(t in body for t in q) / len(q)
    head = set(tokenize(chunk.title + " " + chunk.section))
    head_boost = 0.25 * (sum(t in head for t in q) / len(q))
    bigrams = {" ".join(p) for p in pairwise(q)}
    text_norm = " ".join(tokenize(chunk.text))
    phrase = 0.15 * (sum(b in text_norm for b in bigrams) / len(bigrams)) if bigrams else 0.0
    return coverage + head_boost + phrase


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.chunks = chunks
        self.embedder = embedder or get_embedder(self.s)
        self.bm25 = BM25([f"{c.title} {c.section} {c.text}" for c in chunks])
        self.vectors = self.embedder.embed([f"{c.title} {c.section} {c.text}" for c in chunks])

    @classmethod
    def from_directory(cls, path=None, settings: Settings | None = None) -> HybridIndex:
        s = settings or get_settings()
        return cls(load_directory(path or s.docs_dir, s.chunk_chars, s.chunk_overlap), settings=s)

    def add_chunks(self, new: list[Chunk]) -> None:
        self.__init__(self.chunks + new, self.embedder, self.s)  # rebuild (fine at this scale)

    # --- access control -------------------------------------------------------------
    def allowed_indices(self, role: str) -> set[int]:
        clearance = ROLE_CLEARANCE.get(role, -1)  # unknown role => no access
        return {i for i, c in enumerate(self.chunks) if c.level <= clearance}

    # --- retrieval modes (also used for ablations in evals) ---------------------------
    def search(self, query: str, role: str, k: int | None = None, mode: str = "hybrid+rerank") -> list[Hit]:
        k = k or self.s.top_k
        allowed = self.allowed_indices(role)
        if not allowed:
            return []
        cand_k = self.s.candidate_k

        sparse = self.bm25.scores(query, allowed)
        sparse_rank = sorted(sparse, key=sparse.get, reverse=True)[:cand_k]

        qv = self.embedder.embed([query])[0]
        dense = {i: cosine(qv, self.vectors[i]) for i in allowed}
        dense_rank = [i for i in sorted(dense, key=dense.get, reverse=True)[:cand_k] if dense[i] > 0.05]

        if mode == "bm25":
            fused = {i: sparse[i] for i in sparse_rank}
        elif mode == "dense":
            fused = {i: dense[i] for i in dense_rank}
        else:
            fused = rrf([sparse_rank, dense_rank])

        ranked = sorted(fused, key=fused.get, reverse=True)[:cand_k]
        if mode.endswith("rerank") and ranked:
            top = max(fused[i] for i in ranked) or 1.0  # fused-rank score is a small tiebreaker
            scored = {i: lexical_rerank(query, self.chunks[i]) + 0.2 * fused[i] / top for i in ranked}
            ranked = sorted(scored, key=scored.get, reverse=True)
            fused = scored
        return [Hit(self.chunks[i], round(fused[i], 4), {"bm25": sparse.get(i), "dense": dense.get(i)})
                for i in ranked[:k]]
