"""Layout-aware PDF -> structured blocks (headings, paragraphs, tables).

Parser: PyMuPDF4LLM (fast, CPU-only, font-size based heading levels,
native table detection).

Output: a flat list of Block objects in reading order, each with a page number.
Tables split across pages are merged and repeated header rows are repaired.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
NUMBERED_RE = re.compile(r"^((?:\d+\.)*\d+)\.?\s+(\S.*)$")          # "2.1.3 Title"
CAPTION_RE = re.compile(r"^\s*(Table|Tab\.)\s*([A-Z]?\d+[a-z]?)\s*[:.\-–]?\s*(.*)$", re.I)
TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


@dataclass
class Block:
    kind: str                     # "heading" | "text" | "table"
    text: str = ""
    level: int = 0                # heading level
    page: int = 1
    header: list[str] = field(default_factory=list)   # table
    rows: list[list[str]] = field(default_factory=list)
    caption: str = ""
    label: str = ""               # e.g. "Table 2"
    pages: list[int] = field(default_factory=list)


def _clean_inline(s: str) -> str:
    s = re.sub(r"[*_`]+", "", s)          # strip bold/italic markers
    return re.sub(r"\s+", " ", s).strip()


def _split_row(line: str) -> list[str]:
    line = line.strip().strip("|")
    return [c.strip() for c in line.split("|")]


def heading_level(title: str, md_level: int) -> int:
    """Numbering ("2.1.1") beats font size when present: it is the author's own hierarchy."""
    m = NUMBERED_RE.match(title)
    if m and len(m.group(1)) < 12:
        return m.group(1).count(".") + 1
    return md_level


def _parse_markdown_page(md: str, page: int) -> list[Block]:
    blocks: list[Block] = []
    lines = md.splitlines()
    i, para = 0, []

    def flush():
        if para:
            t = _clean_inline(" ".join(para))
            if t:
                blocks.append(Block("text", t, page=page))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        h = HEADING_RE.match(ln)
        if h:
            flush()
            title = _clean_inline(h.group(2))
            if title:
                blocks.append(Block("heading", title, level=heading_level(title, len(h.group(1))), page=page))
            i += 1
            continue
        if TABLE_LINE_RE.match(ln):
            flush()
            tl = []
            while i < len(lines) and TABLE_LINE_RE.match(lines[i]):
                tl.append(lines[i]); i += 1
            rows = [_split_row(x) for x in tl if not SEP_RE.match(x)]
            if rows:
                blocks.append(Block("table", page=page, header=[_clean_inline(c) for c in rows[0]],
                                    rows=[[_clean_inline(c) for c in r] for r in rows[1:]], pages=[page]))
            continue
        if not ln.strip():
            flush()
        else:
            para.append(ln)
        i += 1
    flush()
    return blocks


def _repair_br_header(tb: Block) -> None:
    """PyMuPDF sometimes fuses a repeated header with the first data row: 'Col<br>val'."""
    if tb.header and all("<br>" in c for c in tb.header):
        parts = [c.split("<br>", 1) for c in tb.header]
        tb.header = [p[0].strip() for p in parts]
        tb.rows.insert(0, [p[1].strip() for p in parts])
    tb.header = [c.replace("<br>", " ") for c in tb.header]
    tb.rows = [[c.replace("<br>", " ") for c in r] for r in tb.rows]


def _attach_captions_and_merge(blocks: list[Block]) -> list[Block]:
    out: list[Block] = []
    for b in blocks:
        if b.kind == "table":
            _repair_br_header(b)
            # caption = preceding short text starting with "Table N"
            if out and out[-1].kind == "text" and CAPTION_RE.match(out[-1].text) and len(out[-1].text) < 300:
                cap = out.pop()
                m = CAPTION_RE.match(cap.text)
                b.caption, b.label = cap.text, f"Table {m.group(2)}"
            # continuation: previous block is a table (only page break between) with same columns
            prev = out[-1] if out else None
            if (prev is not None and prev.kind == "table" and not b.caption
                    and len(prev.header) == len(b.header)):
                same_header = [h.lower() for h in prev.header] == [h.lower() for h in b.header]
                prev.rows.extend(b.rows if same_header else [b.header] + b.rows)
                prev.pages = sorted(set(prev.pages + b.pages))
                continue
        elif b.kind == "text" and out and out[-1].kind == "table":
            m = CAPTION_RE.match(b.text)          # caption placed *below* table
            if m and not out[-1].caption and len(b.text) < 300:
                out[-1].caption, out[-1].label = b.text, f"Table {m.group(2)}"
                continue
        out.append(b)
    return out


def parse_pdf(path: str) -> list[Block]:
    """PyMuPDF4LLM only: fast, CPU-light, no ML models, so it fits the free cloud host.
    (The Docling pipeline in backend/ gives better tables and runs locally.)"""
    import pymupdf4llm
    pages = pymupdf4llm.to_markdown(path, page_chunks=True, show_progress=False, use_ocr=False)
    blocks: list[Block] = []
    for idx, p in enumerate(pages):
        meta = p.get("metadata", {})
        pg = meta.get("page") or meta.get("page_number") or idx + 1
        blocks += _parse_markdown_page(p["text"], int(pg))
    return _attach_captions_and_merge(blocks)
