"""Central configuration. Everything is overridable via environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

# Role -> maximum clearance level it can read. Higher role inherits lower levels.
ACCESS_LEVELS = {"public": 0, "internal": 1, "confidential": 2}
ROLE_CLEARANCE = {"guest": 0, "employee": 1, "admin": 2}


@dataclass
class Settings:
    # LLM: mock | openai | anthropic | ollama   (mock = deterministic, offline, free)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))

    # Embeddings: hashing (offline) | sentence-transformers
    embedder: str = field(default_factory=lambda: os.getenv("EMBEDDER", "hashing"))
    st_model: str = field(default_factory=lambda: os.getenv("ST_MODEL", "BAAI/bge-small-en-v1.5"))

    # Retrieval
    docs_dir: Path = field(default_factory=lambda: Path(os.getenv("DOCS_DIR", ROOT / "data" / "docs")))
    chunk_chars: int = int(os.getenv("CHUNK_CHARS", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    candidate_k: int = int(os.getenv("CANDIDATE_K", "12"))

    # Agent
    max_rewrites: int = int(os.getenv("MAX_REWRITES", "2"))
    trace_dir: Path = field(default_factory=lambda: Path(os.getenv("TRACE_DIR", ROOT / "traces")))
    write_traces: bool = os.getenv("WRITE_TRACES", "1") == "1"

    # API auth: "key:role,key:role". Demo keys are used when unset.
    api_keys: str = field(default_factory=lambda: os.getenv(
        "API_KEYS", "demo-guest:guest,demo-employee:employee,demo-admin:admin"))


def get_settings() -> Settings:
    return Settings()
