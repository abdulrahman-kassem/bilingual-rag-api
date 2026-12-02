"""In-memory document store: documents, chunks and the search index."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .retriever import BM25Index
from .text import chunk_text, detect_language, tokenize


@dataclass
class Chunk:
    doc_id: str
    title: str
    chunk_id: int
    text: str
    tokens: list[str] = field(default_factory=list)


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    lang: str
    chunk_ids: list[int] = field(default_factory=list)


def slugify(title: str) -> str:
    """Turn a title into a stable, URL-safe document id."""
    text = unicodedata.normalize("NFKC", title).lower()
    text = re.sub(r"[^0-9a-z\u0621-\u064a]+", "-", text).strip("-")
    return text or "document"


class DocumentStore:
    """Holds every document and chunk, and the BM25 index over the chunks."""

    def __init__(self, chunk_chars: int = 700, chunk_overlap: int = 120) -> None:
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self._chunks: list[Chunk] = []
        self._documents: dict[str, Document] = {}
        self._index = BM25Index()

    # -- reads -----------------------------------------------------------
    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[Document]:
        return sorted(self._documents.values(), key=lambda doc: doc.doc_id)

    def chunk(self, index: int) -> Chunk:
        return self._chunks[index]

    def get_document(self, doc_id: str) -> Document | None:
        return self._documents.get(doc_id)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        hits = self._index.search(tokenize(query), k=k)
        return [(self._chunks[hit.index], hit.score) for hit in hits]

    # -- writes ----------------------------------------------------------
    def add_document(self, title: str, text: str, doc_id: str | None = None) -> Document:
        doc_id = doc_id or slugify(title)
        if doc_id in self._documents:
            self.remove_document(doc_id)

        document = Document(
            doc_id=doc_id,
            title=title.strip(),
            text=text,
            lang=detect_language(f"{title} {text}"),
        )
        title_tokens = tokenize(document.title)
        for chunk_id, piece in enumerate(
            chunk_text(text, max_chars=self.chunk_chars, overlap=self.chunk_overlap)
        ):
            # Title tokens are appended to every chunk so that a chunk from the
            # right document outranks a passing mention in another document.
            tokens = tokenize(piece) + title_tokens
            self._chunks.append(
                Chunk(
                    doc_id=doc_id,
                    title=document.title,
                    chunk_id=chunk_id,
                    text=piece,
                    tokens=tokens,
                )
            )
            document.chunk_ids.append(len(self._chunks) - 1)

        self._documents[doc_id] = document
        self._rebuild()
        return document

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self._documents:
            return False
        self._chunks = [chunk for chunk in self._chunks if chunk.doc_id != doc_id]
        del self._documents[doc_id]
        for document in self._documents.values():
            document.chunk_ids = [
                i for i, chunk in enumerate(self._chunks) if chunk.doc_id == document.doc_id
            ]
        self._rebuild()
        return True

    def load_directory(self, path: Path | str) -> int:
        """Load every .md/.txt file in a directory. Returns the number loaded."""
        directory = Path(path)
        if not directory.exists():
            return 0
        loaded = 0
        for file_path in sorted(directory.iterdir()):
            if file_path.suffix.lower() not in {".md", ".txt", ".markdown"}:
                continue
            if not file_path.is_file():
                continue
            raw = file_path.read_text(encoding="utf-8")
            title, body = _split_title(raw, file_path.stem)
            self.add_document(title=title, text=body, doc_id=file_path.stem)
            loaded += 1
        return loaded

    def _rebuild(self) -> None:
        self._index.build([chunk.tokens for chunk in self._chunks])


def _split_title(raw: str, fallback: str) -> tuple[str, str]:
    """Use the first markdown heading (or first line) as the title."""
    lines = raw.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or fallback, "\n".join(lines[i + 1 :]).strip()
        return fallback.replace("_", " ").replace("-", " ").title(), raw.strip()
    return fallback, raw.strip()
