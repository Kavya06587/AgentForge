"""LLM abstraction. Zero third-party dependencies (stdlib HTTP) so it runs anywhere.

Providers:
  mock       deterministic offline emulator (default; used by tests/CI/evals)
  openai     any OpenAI-compatible API (OpenAI, Groq, Together, vLLM, LM Studio ...) via LLM_BASE_URL
  ollama     local models, e.g. LLM_MODEL=llama3.1  (free, private)
  anthropic  Claude via the Messages API
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from . import prompts
from .config import Settings, get_settings
from .text import content_tokens, sentences, stem, tokenize


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLM(Protocol):
    name: str

    def complete(self, prompt: str, system: str = prompts.SYSTEM) -> LLMResult: ...


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def extract_json(text: str) -> dict:
    """Robustly pull the first JSON object out of an LLM reply."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def _post(url: str, headers: dict, payload: dict, timeout: int = 90) -> dict:
    for attempt in range(4):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "AgentForge/1.0",
                **headers,
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())

        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise

            retry_after = exc.headers.get("Retry-After")

            try:
                wait = float(retry_after) if retry_after else 5 * (2 ** attempt)
            except ValueError:
                wait = 5 * (2 ** attempt)

            print(f"Rate limited by API. Retrying in {wait:.1f} seconds...")
            time.sleep(wait)

    raise RuntimeError("API request failed after retries")


class OpenAICompatLLM:
    def __init__(self, s: Settings, default_url: str, default_model: str):
        self.base = (s.llm_base_url or default_url).rstrip("/")
        self.model = s.llm_model or default_model
        self.key = s.llm_api_key
        self.name = f"openai-compat:{self.model}"

    def complete(self, prompt: str, system: str = prompts.SYSTEM) -> LLMResult:
        data = _post(
            f"{self.base}/chat/completions",
            {"Authorization": f"Bearer {self.key}"},
            {"model": self.model, "temperature": 0,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
        )
        usage = data.get("usage", {})
        return LLMResult(data["choices"][0]["message"]["content"],
                         usage.get("prompt_tokens", _approx_tokens(prompt)),
                         usage.get("completion_tokens", 0))


class AnthropicLLM:
    def __init__(self, s: Settings):
        self.base = (s.llm_base_url or "https://api.anthropic.com").rstrip("/")
        self.model = s.llm_model or "claude-sonnet-5-5"
        self.key = s.llm_api_key
        self.name = f"anthropic:{self.model}"

    def complete(self, prompt: str, system: str = prompts.SYSTEM) -> LLMResult:
        data = _post(
            f"{self.base}/v1/messages",
            {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
            {"model": self.model, "max_tokens": 1024, "temperature": 0, "system": system,
             "messages": [{"role": "user", "content": prompt}]},
        )
        usage = data.get("usage", {})
        text = "".join(b.get("text", "") for b in data.get("content", []))
        return LLMResult(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


# --------------------------------------------------------------------------------------
# Deterministic offline LLM. It is NOT a toy "return a constant": it implements each agent
# step with real heuristics so the full pipeline, tests and evals run with no API key.
# --------------------------------------------------------------------------------------
_SYNONYMS = {
    "refund": ["reimbursement", "money back", "cancel"], "leave": ["vacation", "pto", "time off"],
    "vacation": ["leave", "pto"], "price": ["cost", "fee", "pricing"], "salary": ["compensation", "pay"],
    "outage": ["incident", "downtime"], "password": ["credential", "login"], "limit": ["quota", "cap", "rate"],
}


def _passages(prompt: str, header: str) -> list[tuple[int, str]]:
    part = prompt.split(header, 1)[-1]
    items = re.findall(r"^\[(\d+)\]\s*(.*?)(?=^\[\d+\]|\Z)", part, re.DOTALL | re.MULTILINE)
    return [(int(i), t.strip()) for i, t in items]


def _split_title(text: str) -> tuple[str, str]:
    if " :: " in text:
        title, body = text.split(" :: ", 1)
        return title, body
    return "", text


def _field(prompt: str, name: str) -> str:
    m = re.search(rf"^{name}:\s*(.*)$", prompt, re.MULTILINE)
    return m.group(1).strip() if m else ""


class MockLLM:
    name = "mock"

    def complete(self, prompt: str, system: str = prompts.SYSTEM) -> LLMResult:
        task = _field(prompt, "TASK")
        out = getattr(self, f"_{task}", lambda p: "{}")(prompt)
        return LLMResult(out, _approx_tokens(system + prompt), _approx_tokens(out))

    def _route(self, p: str) -> str:
        q = _field(p, "QUESTION").lower()
        if re.search(r"\d+(\.\d+)?\s*([-+*/x×%^])\s*\d+", q) or re.search(r"\b(calculate|compute)\b", q):
            return '{"route": "calc"}'
        if re.fullmatch(r"(hi|hello|hey|thanks|thank you|good (morning|evening))[ !.]*", q):
            return '{"route": "chitchat"}'
        return '{"route": "rag"}'

    def _decompose(self, p: str) -> str:
        q = _field(p, "QUESTION").rstrip("?. ")
        parts = [x.strip() for x in re.split(r"\s+and\s+(?=(?:what|how|who|when|where|which|is|are|can|do|does)\b)", q, flags=re.IGNORECASE)]
        if len(parts) == 1:
            parts = [x.strip() for x in q.split(" and ")] if all(len(x.split()) >= 4 for x in q.split(" and ")) else [q]
        return json.dumps({"sub_questions": [x + "?" for x in parts if x][:3]})

    def _grade(self, p: str) -> str:
        q = content_tokens(_field(p, "QUESTION"))
        rel = []
        for i, text in _passages(p, "PASSAGES:"):
            overlap = len(q & content_tokens(text))
            if q and overlap >= min(2, len(q)) and overlap / len(q) >= 0.3:
                rel.append(i)
        return json.dumps({"relevant": rel})

    def _rewrite(self, p: str) -> str:
        q = _field(p, "QUESTION")
        toks = tokenize(q)
        extra = [s for t in toks for key, syn in _SYNONYMS.items() if stem(key) == t for s in syn]
        return json.dumps({"query": " ".join(toks + extra)})

    def _generate(self, p: str) -> str:
        q = content_tokens(_field(p, "QUESTION"))
        best: dict[int, tuple[int, int, str]] = {}  # best sentence per passage => covers multi-hop questions
        for i, text in _passages(p, "CONTEXT:"):
            title, text = _split_title(text)
            head = content_tokens(title)  # heading words count as evidence (e.g. "Refund Window")
            for s in sentences(text):
                ov = len(q & (content_tokens(s) | head))
                if q and ov >= min(2, len(q)) and ov / len(q) >= 0.34 and ov > best.get(i, (0,))[0]:
                    best[i] = (ov, i, s)
        scored = list(best.values())
        if not scored:
            return "I don't have enough information in the knowledge base to answer that."
        top = sorted(scored, key=lambda x: -x[0])[:3]
        top.sort(key=lambda x: x[1])
        return " ".join(f"{s.rstrip('.')} [{i}]." for _, i, s in top)

    def _verify(self, p: str) -> str:
        answer = _field(p, "ANSWER")
        ctx = {t for _, text in _passages(p, "CONTEXT:") for t in tokenize(text)}
        unsupported = []
        for s in sentences(re.sub(r"\[\d+\]", "", answer)):
            toks = tokenize(s)
            if toks and sum(t in ctx for t in toks) / len(toks) < 0.6:
                unsupported.append(s)
        return json.dumps({"grounded": not unsupported, "unsupported": unsupported})


def get_llm(settings: Settings | None = None) -> LLM:
    s = settings or get_settings()
    p = s.llm_provider.lower()
    if p == "mock":
        return MockLLM()
    if p == "openai":
        return OpenAICompatLLM(s, "https://api.openai.com/v1", "gpt-4o-mini")
    if p == "ollama":
        return OpenAICompatLLM(s, "http://localhost:11434/v1", "llama3.1")
    if p == "anthropic":
        return AnthropicLLM(s)
    raise ValueError(f"Unknown LLM_PROVIDER '{s.llm_provider}'")
