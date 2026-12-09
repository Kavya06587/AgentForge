"""A minimal state-graph engine (LangGraph-style) so control flow is explicit, testable and
dependency-free: nodes mutate a shared state, conditional edges choose the next node."""
from __future__ import annotations

from collections.abc import Callable

END = "__end__"
State = dict


class StateGraph:
    def __init__(self, max_steps: int = 25):
        self.nodes: dict[str, Callable[[State], State | None]] = {}
        self.edges: dict[str, str | Callable[[State], str]] = {}
        self.entry: str | None = None
        self.max_steps = max_steps

    def add_node(self, name: str, fn: Callable[[State], State | None]) -> StateGraph:
        self.nodes[name] = fn
        return self

    def set_entry(self, name: str) -> StateGraph:
        self.entry = name
        return self

    def add_edge(self, src: str, dst: str) -> StateGraph:
        self.edges[src] = dst
        return self

    def add_conditional_edges(self, src: str, router: Callable[[State], str]) -> StateGraph:
        self.edges[src] = router
        return self

    def run(self, state: State, trace=None) -> State:
        node, steps = self.entry, 0
        while node and node != END:
            steps += 1
            if steps > self.max_steps:
                state["error"] = f"max_steps exceeded at node '{node}'"
                break
            if trace is not None:
                with trace.span(node):
                    state = self.nodes[node](state) or state
            else:
                state = self.nodes[node](state) or state
            state.setdefault("path", []).append(node)
            nxt = self.edges.get(node, END)
            node = nxt(state) if callable(nxt) else nxt
        return state

    def to_mermaid(self) -> str:
        lines = ["flowchart TD"]
        for src, dst in self.edges.items():
            if isinstance(dst, str):
                lines.append(f"  {src} --> {dst if dst != END else 'END'}")
        return "\n".join(lines)
