"""Document loading + structure-aware chunking with access-control metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import ACCESS_LEVELS


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    access: str = "public"
    meta: dict = field(default_factory=dict)

    @property
    def level(self) -> int:
        return ACCESS_LEVELS[self.access]


def parse_front_matter(raw: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.DOTALL)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2)


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split markdown by headings so chunks never straddle unrelated topics."""
    sections, current, buf = [], "Introduction", []
    for line in body.splitlines():
        if re.match(r"^#{1,4}\s+", line):
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = re.sub(r"^#{1,4}\s+", "", line).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return sections


def window(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):  # prefer to cut on a sentence/line boundary
            cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            end = cut + 1 if cut > start + size // 2 else end
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def chunk_document(doc_id: str, raw: str, size: int = 500, overlap: int = 80) -> list[Chunk]:
    meta, body = parse_front_matter(raw)
    title, access = meta.get("title", doc_id), meta.get("access", "public")
    if access not in ACCESS_LEVELS:
        raise ValueError(f"{doc_id}: unknown access level '{access}'")
    chunks = []
    for section, text in split_sections(body):
        for j, piece in enumerate(window(text, size, overlap)):
            chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, title, section, piece, access, meta))
    return chunks


def load_directory(path: Path, size: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for f in sorted(Path(path).glob("**/*.md")):
        chunks.extend(chunk_document(f.stem, f.read_text(encoding="utf-8"), size, overlap))
    return chunks
