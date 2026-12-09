"""Tiny text utilities shared by retrieval, mock LLM and evals."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    ["a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "be", "been", "do", "does", "did", "how", "what", "which", "who", "when", "where", "why", "can", "i", "we", "you", "they", "it", "its", "this", "that", "these", "those", "with", "by", "as", "at", "from", "my", "our", "your", "their", "me", "us", "have", "has", "had", "will", "would", "should", "could", "there", "any", "all", "per", "about", "into", "than", "then", "so", "if", "not", "no"]
)
GENERIC = frozenset(["day", "week", "month", "year", "time", "number", "policy", "company", "many", "much", "get", "give", "tell"])
_WORD = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = _WORD.findall(text.lower())
    if not keep_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -*#>") for p in parts if len(p.strip()) > 3]


def content_tokens(text: str) -> set[str]:
    """Tokens that carry topical signal (drops generic words like 'day'/'year')."""
    return {t for t in tokenize(text) if t not in GENERIC}
