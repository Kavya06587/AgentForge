"""Expose the knowledge base as an MCP (Model Context Protocol) server so Claude Desktop,
Cursor, or any MCP client can use it as a tool.   pip install -e .[mcp]  &&  python -m agentforge.mcp_server

The role is fixed per server process (MCP_ROLE, default 'employee') - clients cannot escalate."""
from __future__ import annotations

import os

from .agent import build_agent

ROLE = os.getenv("MCP_ROLE", "employee")


def main() -> None:  # pragma: no cover - requires the optional `mcp` package
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as e:
        raise SystemExit("Install the MCP extra first: pip install -e '.[mcp]'") from e

    agent = build_agent()
    mcp = FastMCP("agentforge")

    @mcp.tool()
    def search_knowledge_base(query: str, k: int = 4) -> list[dict]:
        """Hybrid-search the company knowledge base (RBAC-filtered)."""
        return [{"doc": h.chunk.doc_id, "section": h.chunk.section, "text": h.chunk.text, "score": h.score}
                for h in agent.index.search(query, ROLE, k=k)]

    @mcp.tool()
    def ask_agent(question: str) -> dict:
        """Ask the full agentic RAG pipeline; returns a grounded, cited answer."""
        r = agent.ask(question, ROLE)
        return {"answer": r.answer, "citations": [{"doc": c["doc"], "section": c["section"]} for c in r.citations]}

    mcp.run()


if __name__ == "__main__":
    main()
