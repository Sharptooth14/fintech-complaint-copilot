"""Policy corpus parsing and chunking.

Markdown documents with a small front matter block are split by ``##`` headings, then into
token windows of at most ``max_tokens`` with ``overlap`` tokens of overlap, cutting at a
sentence boundary when one is near. Chunk ids are a hash of (doc_id, section, position), so
re-running on unchanged inputs yields identical ids and the retrieval eval set stays valid.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

MAX_TOKENS = 260
OVERLAP = 40
MAX_CHARS = 1200

# A tokenizer returns the character span (start, end) of every token in the text.
Tokenize = Callable[[str], Sequence[tuple[int, int]]]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    source: str
    products: tuple[str, ...]
    source_url: str
    body: str
    meta: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    position: int
    text: str
    source: str
    products: tuple[str, ...]
    source_url: str

    @property
    def text_sha(self) -> str:
        return hashlib.sha1(self.text.encode(), usedforsecurity=False).hexdigest()[:12]

    def embedding_text(self) -> str:
        return f"{self.doc_title} | {self.section}\n{self.text}"


def parse_document(raw: str) -> Document:
    if not raw.startswith("---\n"):
        raise ValueError("document must start with front matter")
    header, body = raw[4:].split("\n---\n", 1)
    meta: dict[str, str] = {}
    for line in header.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')
    products = tuple(
        p.strip() for p in meta.get("products", "").strip("[]").split(",") if p.strip()
    )
    for key in ("doc_id", "title", "source", "source_url"):
        if key not in meta:
            raise ValueError(f"front matter missing {key!r}")
    return Document(
        doc_id=meta["doc_id"],
        title=meta["title"],
        source=meta["source"],
        products=products,
        source_url=meta["source_url"],
        body=body.strip() + "\n",
        meta=meta,
    )


def load_corpus(root: Path) -> list[Document]:
    return [parse_document(p.read_text()) for p in sorted(root.rglob("*.md"))]


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split on ``##`` headings. Text before the first heading becomes section 'Overview'."""
    sections: list[tuple[str, str]] = []
    current: str = "Overview"
    buf: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return sections


def window_text(
    text: str,
    tokenize: Tokenize,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
    max_chars: int = MAX_CHARS,
) -> list[str]:
    spans = list(tokenize(text))
    if not spans:
        return []
    n = len(spans)
    pieces: list[str] = []
    start = 0
    while start < n:
        end = min(start + max_tokens, n)
        # Respect the character cap.
        while end > start + 1 and spans[end - 1][1] - spans[start][0] > max_chars:
            end -= 1
        if end < n:
            end = _boundary(text, spans, start, end)
        pieces.append(text[spans[start][0] : spans[end - 1][1]].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return pieces


def _boundary(text: str, spans: Sequence[tuple[int, int]], start: int, end: int) -> int:
    """Move ``end`` back to a paragraph break, else a sentence end, in the window's last third."""
    floor = start + (end - start) * 2 // 3
    candidates = range(end, floor, -1)
    for k in candidates:  # paragraph break between token k-1 and token k
        if "\n" in text[spans[k - 1][1] : spans[k][0]]:
            return k
    for k in candidates:  # sentence end on token k-1
        if text[spans[k - 1][1] - 1] in ".;" and text[spans[k][0]].isupper():
            return k
    return end


def make_chunk_id(doc_id: str, section: str, position: int) -> str:
    digest = hashlib.sha1(
        f"{doc_id}|{section}|{position}".encode(), usedforsecurity=False
    ).hexdigest()[:10]
    return f"{doc_id}:{digest}"


def chunk_document(doc: Document, tokenize: Tokenize) -> list[Chunk]:
    chunks: list[Chunk] = []
    position = 0
    for section, text in split_sections(doc.body):
        for piece in window_text(text, tokenize):
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc.doc_id, section, position),
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section=section,
                    position=position,
                    text=piece,
                    source=doc.source,
                    products=doc.products,
                    source_url=doc.source_url,
                )
            )
            position += 1
    return chunks
