"""FastAPI service with API-key -> role auth (RBAC), tracing and a health endpoint.
Run: uvicorn agentforge.api:app --reload      Docs: http://localhost:8000/docs"""
from __future__ import annotations

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .agent import build_agent
from .config import ACCESS_LEVELS, get_settings
from .ingest import chunk_document

settings = get_settings()
agent = build_agent(settings)
KEYS = dict(p.split(":", 1) for p in settings.api_keys.split(",") if ":" in p)

app = FastAPI(title="AgentForge", version=__version__,
              description="Secure, evaluated agentic RAG with RBAC, guardrails and tracing.")


def current_role(x_api_key: str = Header(default="", description="e.g. demo-guest / demo-employee / demo-admin")) -> str:
    role = KEYS.get(x_api_key)
    if not role:
        raise HTTPException(401, "invalid or missing X-API-Key")
    return role


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)


class IngestRequest(BaseModel):
    doc_id: str = Field(pattern=r"^[\w\-]+$")
    markdown: str  # may include front-matter: title + access (public|internal|confidential)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "chunks": len(agent.index.chunks), "llm": agent.llm.name}


@app.post("/ask")
def ask(req: AskRequest, role: str = Depends(current_role)):
    r = agent.ask(req.question, role)
    return {"role": role, **r.__dict__}


@app.post("/ingest")
def ingest(req: IngestRequest, role: str = Depends(current_role)):
    if role != "admin":
        raise HTTPException(403, "only admin can ingest documents")
    try:
        chunks = chunk_document(req.doc_id, req.markdown, settings.chunk_chars, settings.chunk_overlap)
    except ValueError as e:
        raise HTTPException(422, f"{e}. Valid access levels: {list(ACCESS_LEVELS)}")
    agent.index.add_chunks(chunks)
    return {"ingested_chunks": len(chunks), "total_chunks": len(agent.index.chunks)}
