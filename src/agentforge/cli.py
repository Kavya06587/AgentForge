"""CLI:  agentforge ask "question" --role employee   |   agentforge chat --role admin"""
from __future__ import annotations

import argparse
import json

from .agent import build_agent
from .config import ROLE_CLEARANCE


def main() -> None:
    ap = argparse.ArgumentParser(prog="agentforge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ask", "chat"):
        p = sub.add_parser(name)
        p.add_argument("--role", default="guest", choices=list(ROLE_CLEARANCE))
        p.add_argument("--json", action="store_true", help="print full response incl. trace")
        if name == "ask":
            p.add_argument("question")
    sub.add_parser("graph", help="print the agent graph as Mermaid")
    a = ap.parse_args()
    agent = build_agent()

    if a.cmd == "graph":
        print(agent.graph.to_mermaid())
        return
    questions = [a.question] if a.cmd == "ask" else iter(lambda: input("you> ").strip(), "exit")
    for q in questions:
        r = agent.ask(q, a.role)
        if a.json:
            print(json.dumps(r.__dict__, indent=2, default=str))
        else:
            print(f"\n{r.answer}")
            for c in r.citations:
                print(f"  [{c['n']}] {c['title']} > {c['section']} ({c['access']})")
            print(f"  path: {' -> '.join(r.path)} | {r.trace['llm_calls']} LLM calls, {r.trace['total_ms']} ms\n")


if __name__ == "__main__":
    main()
