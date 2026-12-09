"""Lightweight observability: per-request trace with spans, latency, token and cost estimates."""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Span:
    name: str
    start: float
    duration_ms: float = 0.0
    attrs: dict = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    spans: list[Span] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    started: float = field(default_factory=time.perf_counter)

    @contextmanager
    def span(self, name: str, **attrs):
        s = Span(name=name, start=time.perf_counter(), attrs=dict(attrs))
        try:
            yield s
        finally:
            s.duration_ms = round((time.perf_counter() - s.start) * 1000, 2)
            self.spans.append(s)

    def add_llm(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.llm_calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    @property
    def total_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 2)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "total_ms": self.total_ms,
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "spans": [{"name": s.name, "ms": s.duration_ms, **s.attrs} for s in self.spans],
        }

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.trace_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path
