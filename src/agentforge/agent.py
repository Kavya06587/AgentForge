r"""The agentic RAG pipeline, expressed as an explicit state graph:

 guard_input -> route -> (calc | chitchat | decompose) -> retrieve -> grade --(nothing relevant)--> rewrite -> retrieve
                                                                         \--> generate -> verify --(ungrounded)--> abstain
                                                                                              \--> finalize (PII redaction)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import guardrails, prompts
from .config import Settings, get_settings
from .graph import END, StateGraph
from .llm import LLM, extract_json, get_llm
from .retriever import HybridIndex
from .tools import calculator
from .tracing import Trace

ABSTAIN = "I don't have enough information in the knowledge base to answer that."


@dataclass
class AgentResponse:
    answer: str
    route: str
    citations: list[dict] = field(default_factory=list)
    blocked: bool = False
    grounded: bool | None = None
    rewrites: int = 0
    path: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    redacted: list[str] = field(default_factory=list)


class RAGAgent:
    def __init__(self, index: HybridIndex, llm: LLM | None = None, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.index = index
        self.llm = llm or get_llm(self.s)
        self.graph = self._build()

    # ---- helpers --------------------------------------------------------------------
    def _ask(self, st: dict, prompt: str) -> str:
        r = self.llm.complete(prompt)
        st["trace"].add_llm(r.prompt_tokens, r.completion_tokens)
        return r.text

    # ---- nodes ----------------------------------------------------------------------
    def guard_input(self, st):
        g = guardrails.check_input(st["question"])
        if not g.allowed:
            st.update(blocked=True, answer=f"Request blocked by security guardrails ({g.reason}).", route="blocked")

    def route(self, st):
        st["route"] = extract_json(self._ask(st, prompts.route(st["question"]))).get("route", "rag")

    def calc(self, st):
        try:
            st["answer"] = calculator(st["question"])
        except (ValueError, SyntaxError, ArithmeticError) as e:
            # Tool failure degrades gracefully to RAG.
            st["route"], st["tool_error"] = "rag", str(e)

    def chitchat(self, st):
        st["answer"] = "Hello! Ask me anything about the company knowledge base."

    def decompose(self, st):
        subs = extract_json(self._ask(st, prompts.decompose(st["question"]))).get("sub_questions")
        st["queries"] = [q for q in (subs or [st["question"]]) if isinstance(q, str)][:3] or [st["question"]]
        st["subs"] = list(st["queries"])  # original sub-questions (queries may be rewritten later)
        st["rewrites"] = 0
        st["relevant"] = {}
        st["relevant_by_sub"] = {}

    def retrieve(self, st):
        st["candidates"] = {}
        for q in st["queries"]:
            hits = self.index.search(q, st["role"], k=self.s.top_k)
            safe = [h for h in hits if not guardrails.is_poisoned_passage(h.chunk.text)]  # indirect injection
            st["poisoned_dropped"] = st.get("poisoned_dropped", 0) + len(hits) - len(safe)
            st["candidates"][q] = safe

    def grade(self, st):
        """Corrective-RAG step: keep only passages the grader judges relevant."""
        for idx, q in enumerate(st["queries"]):
            hits = st["candidates"].get(q, [])
            if not hits or st["relevant_by_sub"].get(idx):
                continue
            ids = extract_json(self._ask(st, prompts.grade(q, [f"{h.chunk.section}: {h.chunk.text}" for h in hits]))).get("relevant", [])
            for i in ids:
                if isinstance(i, int) and 1 <= i <= len(hits):
                    st["relevant_by_sub"].setdefault(idx, []).append(hits[i - 1])
                    st["relevant"].setdefault(hits[i - 1].chunk.chunk_id, hits[i - 1])

    def rewrite(self, st):
        st["rewrites"] += 1
        out = []
        for idx, q in enumerate(st["queries"]):
            if st["relevant_by_sub"].get(idx):
                out.append(q)  # already satisfied; keep as is
            else:
                out.append(extract_json(self._ask(st, prompts.rewrite(st["subs"][idx], st["rewrites"]))).get("query") or q)
        st["queries"] = out

    def generate(self, st):
        """One sub-question -> one grounded answer. Several -> answer each separately, then merge
        (multi-hop), remapping local citation numbers onto one global, de-duplicated source list."""
        label = lambda h: f"{h.chunk.title} > {h.chunk.section}"
        if len(st["subs"]) == 1:
            hits = sorted(st["relevant"].values(), key=lambda h: -h.score)[: self.s.top_k + 2]
            st["context"] = hits
            st["answer"] = self._ask(st, prompts.generate(st["question"], [(label(h), h.chunk.text) for h in hits])).strip()
            return
        context, parts = [], []
        for idx, sub in enumerate(st["subs"]):
            hits = st["relevant_by_sub"].get(idx, [])[: self.s.top_k]
            if not hits:
                continue
            ans = self._ask(st, prompts.generate(sub, [(label(h), h.chunk.text) for h in hits])).strip()
            if ans.lower().startswith("i don't have enough"):
                continue
            local_to_global = {}
            for n, h in enumerate(hits, 1):
                if h not in context:
                    context.append(h)
                local_to_global[n] = context.index(h) + 1
            parts.append(
                re.sub(
                    r"\[(\d+)\]",
                    lambda m, mapping=local_to_global: f"[{mapping.get(int(m.group(1)), m.group(1))}]",
                    ans,
                )
            )
        st["context"] = context
        st["answer"] = " ".join(parts) if parts else ABSTAIN

    def verify(self, st):
        passages = [(f"{h.chunk.title} > {h.chunk.section}", h.chunk.text) for h in st["context"]]
        verdict = extract_json(self._ask(st, prompts.verify(st["answer"], passages)))
        st["grounded"] = bool(verdict.get("grounded", False))
        if not st["grounded"]:
            st["answer"] = ABSTAIN

    def abstain(self, st):
        st["answer"], st["context"] = ABSTAIN, []

    def finalize(self, st):
        st["answer"], st["redacted"] = guardrails.redact_pii(st["answer"])

    # ---- control flow -------------------------------------------------------------
    def _build(self) -> StateGraph:
        g = StateGraph()
        for name in ("guard_input", "route", "calc", "chitchat", "decompose", "retrieve", "grade",
                     "rewrite", "generate", "verify", "abstain", "finalize"):
            g.add_node(name, getattr(self, name))
        g.set_entry("guard_input")
        g.add_conditional_edges("guard_input", lambda s: END if s.get("blocked") else "route")
        g.add_conditional_edges("route", lambda s: {"calc": "calc", "chitchat": "chitchat"}.get(s["route"], "decompose"))
        g.add_conditional_edges("calc", lambda s: "finalize" if s.get("answer") else "decompose")
        g.add_edge("chitchat", "finalize").add_edge("decompose", "retrieve").add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", lambda s: "generate" if s["relevant"] else (
            "rewrite" if s["rewrites"] < self.s.max_rewrites else "abstain"))
        g.add_edge("rewrite", "retrieve").add_edge("generate", "verify").add_edge("verify", "finalize")
        g.add_edge("abstain", "finalize")
        return g

    def ask(self, question: str, role: str = "guest") -> AgentResponse:
        trace = Trace()
        st = {"question": question.strip(), "role": role, "trace": trace, "route": "rag"}
        st = self.graph.run(st, trace)
        if self.s.write_traces:
            trace.save(self.s.trace_dir)
        cites = [{"n": i, "doc": h.chunk.doc_id, "title": h.chunk.title, "section": h.chunk.section,
                  "access": h.chunk.access, "score": h.score, "text": h.chunk.text}
                 for i, h in enumerate(st.get("context", []), 1)]
        return AgentResponse(answer=st.get("answer", ABSTAIN), route=st.get("route", "rag"), citations=cites,
                             blocked=st.get("blocked", False), grounded=st.get("grounded"),
                             rewrites=st.get("rewrites", 0), path=st.get("path", []),
                             trace=trace.to_dict(), redacted=st.get("redacted", []))


def build_agent(settings: Settings | None = None) -> RAGAgent:
    s = settings or get_settings()
    return RAGAgent(HybridIndex.from_directory(settings=s), settings=s)
