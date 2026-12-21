"""Upload pipeline: check the PDF -> parse -> structure-aware chunks -> embed -> store -> register.

Also ingests pre-built chunk files (chunks/<doc>.jsonl from the Docling backend) as the public sample.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from typing import Callable

import pymupdf

from .chunker import chunk_blocks
from .config import PUBLIC, SCHEMA_VERSION, Settings
from .parser import parse_pdf
from .store import delete_chunks, point_id, register, uploads_last_24h, vector_store

BATCH = 32
Progress = Callable[[str, float], None]


class UploadError(Exception):
    """A problem the visitor can fix (wrong file, too big, limit reached). Shown as-is in the UI."""


def slug(text: str, n: int = 30) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n] or "doc"


def check_pdf(data: bytes, s: Settings) -> int:
    """Validate before spending any API credits. Returns the page count."""
    if not data.startswith(b"%PDF"):
        raise UploadError("This file is not a PDF.")
    if len(data) > s.max_mb * 1024 * 1024:
        raise UploadError(f"The file is {len(data) / 1e6:.1f} MB; the limit is {s.max_mb} MB.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # noqa: BLE001
        raise UploadError(f"This PDF could not be opened ({type(e).__name__}).") from None
    if doc.needs_pass:
        raise UploadError("This PDF is password-protected.")
    pages = doc.page_count
    if pages > s.max_pages:
        raise UploadError(f"This PDF has {pages} pages; the limit is {s.max_pages}. "
                          f"Split it into smaller parts and upload them separately.")
    if not any(doc[i].get_text().strip() for i in range(min(pages, 5))):
        raise UploadError("No text found on the first pages: this looks like a scanned PDF. "
                          "Scanned PDFs need OCR, which this demo does not run.")
    return pages


def with_retry(fn, attempts: int = 4):
    for i in range(attempts):
        try:
            return fn()
        except Exception:  # noqa: BLE001
            if i == attempts - 1:
                raise
            time.sleep(2 ** i)


def clean_text(t: str) -> str:
    """Remove HTML-ish leftovers from the PDF-to-markdown step (comments, <br>, <sup>)."""
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<br\s*/?>", " ", t)
    t = re.sub(r"</?(sup|sub|span|b|i|em|strong)[^>]*>", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def _store(client, s: Settings, emb, records: list[dict], progress: Progress | None, sparse=None) -> None:
    store = vector_store(client, s, emb, sparse)
    for i in range(0, len(records), BATCH):
        batch = records[i:i + BATCH]
        with_retry(lambda: store.add_texts(
            texts=[r["contextualized_text"] for r in batch],
            metadatas=[{k: v for k, v in r.items() if k != "contextualized_text"} for r in batch],
            ids=[point_id(r["chunk_id"]) for r in batch]))
        if progress:
            progress("Embedding", min(1.0, (i + len(batch)) / len(records)))


def ingest_pdf(client, s: Settings, emb, data: bytes, filename: str, owner: str,
               progress: Progress | None = None, sparse=None, vision=None, share_roles=()) -> dict:
    """Full upload. Raises UploadError for problems the visitor can fix.

    sparse: BM25 sparse model for hybrid search (None = dense only).
    vision: callable(pdf_path, doc_id, page_sections, progress) -> (chunks, stats) that reads equations and
            figures with a vision model (None = text only).
    share_roles: roles (RBAC) that may also see this document, besides its owner."""
    if owner != PUBLIC and uploads_last_24h(client, s, owner) >= s.max_uploads_per_day:
        raise UploadError(f"Upload limit reached ({s.max_uploads_per_day} per day). Delete one or try tomorrow.")
    pages = check_pdf(data, s)
    owner_tag = hashlib.sha1(owner.encode()).hexdigest()[:6]
    doc_id = f"{owner_tag}-{slug(os.path.splitext(filename)[0])}-{uuid.uuid4().hex[:6]}"
    t0 = time.time()

    if progress:
        progress("Reading the PDF", 0.0)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
    vstats: dict = {}
    try:
        blocks = parse_pdf(tmp.name)
        if progress:
            progress("Splitting into sections", 0.0)
        chunks, _ = chunk_blocks(blocks, doc_id)
        if not chunks:
            raise UploadError("No readable text was found in this PDF.")
        if vision is not None:
            page_sections: dict[int, list[str]] = {}
            for c in chunks:                       # section path of the first chunk on each page
                for pg in c.pages:
                    page_sections.setdefault(pg, c.section_path)
            extra, vstats = vision(tmp.name, doc_id, page_sections, progress)
            chunks += extra
    finally:
        os.unlink(tmp.name)

    now = time.time()
    access = [f"role:{r}" for r in share_roles]
    records = [{"chunk_id": c.id, "doc_id": doc_id, "owner": owner, "access": access, "doc_name": filename,
                "kind": c.kind, "headings": c.section_path, "pages": c.pages, "raw_text": clean_text(c.content),
                "contextualized_text": f"{filename}\n{clean_text(c.embed_text)}", "uploaded_at": now,
                "schema_version": SCHEMA_VERSION} for c in chunks]
    try:
        _store(client, s, emb, records, progress, sparse)
    except Exception:
        delete_chunks(client, s, doc_id)       # never leave half a document behind
        raise
    info = {"doc_id": doc_id, "owner": owner, "access": access, "name": filename, "pages": pages,
            "chunks": len(records), "tables": sum(r["kind"] == "table" for r in records),
            "equations": sum(r["kind"] == "equation" for r in records),
            "figures": sum(r["kind"] == "figure" for r in records), "uploaded_at": now,
            "seconds": round(time.time() - t0, 1), **{k: v for k, v in vstats.items() if k.startswith("vision")}}
    register(client, s, info)
    return info


def ingest_chunk_file(client, s: Settings, emb, path: str, name: str, owner: str = PUBLIC, sparse=None) -> dict:
    """Index a chunks/<doc>.jsonl produced by the Docling backend (used for the public sample)."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows:
        raise UploadError(f"{path} is empty")
    doc_id = rows[0]["doc_id"]
    delete_chunks(client, s, doc_id)                    # re-running replaces the sample cleanly
    now = time.time()
    records = [{"chunk_id": r["chunk_id"], "doc_id": doc_id, "owner": owner, "doc_name": name,
                "kind": r.get("kind", "text"), "headings": r.get("headings", []), "pages": r.get("pages", []),
                "raw_text": r["raw_text"], "contextualized_text": f"{name}\n{r['contextualized_text']}",
                "uploaded_at": now, "access": [], "schema_version": SCHEMA_VERSION} for r in rows]
    _store(client, s, emb, records, None, sparse)
    pages = max((p for r in records for p in r["pages"]), default=0)
    info = {"doc_id": doc_id, "owner": owner, "name": name, "pages": pages, "chunks": len(records),
            "tables": sum(r["kind"] == "table" for r in records), "uploaded_at": now, "seconds": 0}
    register(client, s, info)
    return info
