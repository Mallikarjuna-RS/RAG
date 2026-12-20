"""Structure-aware hierarchical chunking.

Design (what makes it better than fixed-size splitting):
  1. Section tree from headings -> every chunk carries its breadcrumb
     ("3 Results > 3.1 Current Density"), prepended to the embedded text
     (contextual chunk headers).
  2. Chunks never cross a section boundary.
  3. Prose is packed sentence-wise up to `max_tokens` with sentence overlap.
  4. Tables are atomic: small tables -> one chunk; large tables -> row groups
     that each repeat the header + caption. Each table chunk also has a
     row-serialised form ("Thiele modulus=0.4; Analytical=0.8929; ...") that
     embeds/BM25-matches far better than pipe markdown.
  5. Parent-child: each chunk points to its section ("parent"), so the
     answerer can expand to the full section (small-to-big retrieval).
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field, asdict
from .parser import Block

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def ntok(s: str) -> int:
    """Cheap token estimate (~0.75 words per token for English)."""
    return int(len(s.split()) / 0.75) + 1


@dataclass
class Chunk:
    id: str
    kind: str                 # "text" | "table"
    section_path: list[str]
    section_id: str
    pages: list[int]
    content: str              # human-readable content shown to the LLM
    embed_text: str           # what gets embedded / BM25-indexed
    table_label: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _breadcrumb(path: list[str]) -> str:
    return " > ".join(path) if path else "(document)"


def _md_table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r + [""] * (len(header) - len(r))) + " |" for r in rows]
    return "\n".join(out)


def _serialise_rows(header, rows) -> str:
    return "\n".join("; ".join(f"{h}={v}" for h, v in zip(header, r) if v) for r in rows)


def chunk_blocks(blocks: list[Block], doc_id: str, max_tokens: int = 350,
                 overlap_sents: int = 1, table_rows_per_chunk: int = 15) -> tuple[list[Chunk], dict]:
    chunks: list[Chunk] = []
    sections: dict[str, dict] = {}
    stack: list[tuple[int, str]] = []        # (level, title)
    buf: list[tuple[str, int]] = []          # (sentence, page)
    n = 0

    def sec_id():
        return "S:" + "/".join(t for _, t in stack) if stack else "S:root"

    def path():
        return [t for _, t in stack]

    def add(kind, content, embed, pages, **kw):
        nonlocal n
        sid = sec_id()
        c = Chunk(f"{doc_id}:{n:04d}", kind, path(), sid, sorted(set(pages)), content, embed, **kw)
        chunks.append(c)
        sections.setdefault(sid, {"path": path(), "chunk_ids": []})["chunk_ids"].append(c.id)
        n += 1

    def flush_text():
        if not buf:
            return
        crumb = _breadcrumb(path())
        cur: list[tuple[str, int]] = []
        for s in buf:
            if cur and ntok(" ".join(x for x, _ in cur + [s])) > max_tokens:
                body = " ".join(x for x, _ in cur)
                add("text", body, f"[{crumb}]\n{body}", [p for _, p in cur])
                cur = cur[-overlap_sents:] if overlap_sents else []
            cur.append(s)
        if cur:
            body = " ".join(x for x, _ in cur)
            add("text", body, f"[{crumb}]\n{body}", [p for _, p in cur])
        buf.clear()

    for b in blocks:
        if b.kind == "heading":
            flush_text()
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            stack.append((b.level, b.text))
            sections.setdefault(sec_id(), {"path": path(), "chunk_ids": []})
        elif b.kind == "text":
            buf.extend((s, b.page) for s in SENT_RE.split(b.text) if s.strip())
        elif b.kind == "table":
            flush_text()
            crumb = _breadcrumb(path())
            label = b.label or "Table"
            cap = b.caption or label
            groups = [b.rows[i:i + table_rows_per_chunk] for i in range(0, max(len(b.rows), 1), table_rows_per_chunk)]
            for gi, g in enumerate(groups):
                part = f" (rows {gi * table_rows_per_chunk + 1}-{gi * table_rows_per_chunk + len(g)} of {len(b.rows)})" if len(groups) > 1 else ""
                content = f"{cap}{part}\n{_md_table(b.header, g)}"
                embed = f"[{crumb}]\n{cap}{part}\nColumns: {', '.join(b.header)}\n{_serialise_rows(b.header, g)}"
                add("table", content, embed, b.pages or [b.page], table_label=label,
                    meta={"header": b.header, "rows": g, "caption": cap})
    flush_text()
    return chunks, sections


def naive_chunks(blocks: list[Block], doc_id: str, size_words: int = 200, overlap: int = 40) -> list[Chunk]:
    """Baseline for ablation: flatten everything to text and cut every N words."""
    words = []
    for b in blocks:
        if b.kind == "table":
            t = (b.caption + "\n" + _md_table(b.header, b.rows)).split()
        else:
            t = b.text.split()
        words += [(w, b.page) for w in t]
    out, i, k = [], 0, 0
    while i < len(words):
        seg = words[i:i + size_words]
        txt = " ".join(w for w, _ in seg)
        out.append(Chunk(f"{doc_id}:n{k:04d}", "text", [], "S:root", sorted({p for _, p in seg}), txt, txt))
        i += size_words - overlap; k += 1
    return out
