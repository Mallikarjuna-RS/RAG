"""docclean.py: repair a DoclingDocument before chunking.

Real PDFs confuse layout models in predictable ways. This module fixes them in place:

  1. front matter      cover, copyright page, table of contents -> removed
  2. running headers   text repeated as a "heading" on many pages -> removed
  3. heading levels    "6.3" must be level 2, "6.1.2" level 3 -> taken from the numbering
  4. missed headings   "9.2 Internal audit" parsed as body text -> promoted to a heading
  5. TOC tables        tables whose last column is mostly page numbers -> removed
  6. split tables      a table continued over several pages (e.g. Annex A) -> merged into
                       one logical table, then turned into one chunk per row ("record")

Every rule is generic, with the document-specific bits passed in as settings.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from docling_core.types.doc import DocItemLabel, DoclingDocument, SectionHeaderItem, TableItem, TextItem, TitleItem

NUMBERED = re.compile(r"^((?:[A-Z]\.)?\d+(?:\.\d+)*)\s+\S")        # "4", "6.1.2", "A.5.1"


@dataclass
class CleanConfig:
    # headings that mark where the real content starts; everything on earlier pages is front matter
    content_start: tuple[str, ...] = ("Foreword", "Introduction", "1 Scope", "Abstract", "1 Introduction")
    # extra headings to always drop (regex); repeated headings are also detected automatically
    noise_headings: tuple[str, ...] = (r"\(continued\)\s*$", r"^©", r"^COPYRIGHT PROTECTED")
    repeat_pages: int = 3                 # same heading text on >= this many pages -> running header
    # heading that starts a run of record tables to merge (None = disable)
    record_section: str | None = r"^Annex A\b"
    record_section_end: str | None = r"^(Bibliography|Annex [B-Z]\b)"


@dataclass
class CleanReport:
    front_matter_pages: list[int] = field(default_factory=list)
    removed_items: int = 0
    removed_headings: list[str] = field(default_factory=list)
    relevelled: list[str] = field(default_factory=list)
    promoted: list[str] = field(default_factory=list)
    removed_toc_tables: int = 0
    merged_tables: int = 0
    dehyphenated: int = 0


HYPHEN_BREAK = re.compile(r"(?<=[a-z])- (?=[a-z])")          # "secu- rity" -> "security"


def dehyphenate(text: str) -> str:
    return HYPHEN_BREAK.sub("", text)


def _page(item) -> int | None:
    return item.prov[0].page_no if getattr(item, "prov", None) else None


def _is_heading(item) -> bool:
    return isinstance(item, (SectionHeaderItem, TitleItem))


def _items(doc: DoclingDocument) -> list:
    return [it for it, _ in doc.iterate_items()]


# --------------------------------------------------------------- 1. front matter
def remove_front_matter(doc: DoclingDocument, cfg: CleanConfig, rep: CleanReport) -> None:
    start_page = None
    for it in _items(doc):
        if _is_heading(it) and any(it.text.strip().startswith(s) for s in cfg.content_start):
            start_page = _page(it)
            break
    if not start_page or start_page <= 1:
        return
    drop = [it for it in _items(doc) if (_page(it) or start_page) < start_page]
    rep.front_matter_pages = list(range(1, start_page))
    rep.removed_items += len(drop)
    if drop:
        doc.delete_items(node_items=drop)


# ---------------------------------------------- 2. running headers / noise headings
def remove_noise_headings(doc: DoclingDocument, cfg: CleanConfig, rep: CleanReport) -> None:
    pages_by_text: dict[str, set] = defaultdict(set)
    for it in _items(doc):
        if _is_heading(it):
            pages_by_text[it.text.strip()].add(_page(it))
    repeated = {t for t, p in pages_by_text.items() if len(p) >= cfg.repeat_pages}
    pats = [re.compile(p, re.I) for p in cfg.noise_headings]
    drop = [it for it in _items(doc) if _is_heading(it)
            and (it.text.strip() in repeated or any(p.search(it.text.strip()) for p in pats))]
    rep.removed_headings = sorted({it.text.strip() for it in drop})
    rep.removed_items += len(drop)
    if drop:
        doc.delete_items(node_items=drop)


# ------------------------------------------------- 0. line-break hyphens
def fix_hyphenation(doc: DoclingDocument, rep: CleanReport) -> None:
    for it in _items(doc):
        if isinstance(it, TextItem) and HYPHEN_BREAK.search(it.text or ""):
            it.text = dehyphenate(it.text)
            rep.dehyphenated += 1


# ------------------------------------------------------- 3-4. heading levels
def fix_heading_levels(doc: DoclingDocument, rep: CleanReport) -> None:
    for it in _items(doc):
        if isinstance(it, SectionHeaderItem):
            m = NUMBERED.match(it.text.strip())
            if m:
                depth = m.group(1).count(".") + 1      # "6" -> 1, "6.1" -> 2, "6.1.2" -> 3
                if it.level != depth:
                    rep.relevelled.append(f"{it.text.strip()[:50]}: L{it.level} -> L{depth}")
                    it.level = depth


LEADING_NUM = re.compile(r"^(\d+(?:\.\d+)+)\s+(?=[A-Z])")          # "9.2 " followed by a capital


def split_leading_headings(text: str, max_words: int = 12) -> tuple[list[tuple[str, str]], str]:
    """'9.2 Internal audit 9.2.1 General The organization shall ...'
       -> ([('9.2', 'Internal audit'), ('9.2.1', 'General')], 'The organization shall ...')
    Title rule (sentence-case headings): the first word, then following words while they are
    lower-case; stop at the next clause number or the next capitalised word."""
    heads, rest = [], text.strip()
    while (m := LEADING_NUM.match(rest)):
        words = rest[m.end():].split()
        title = [words[0]]
        for w in words[1:max_words]:
            if LEADING_NUM.match(w + " X") or not (w[0].islower() or w in {"and", "of", "or", "to", "for", "the", "in"}):
                break
            title.append(w)
        heads.append((m.group(1), " ".join(title)))
        rest = " ".join(words[len(title):])
    return heads, rest


def promote_missed_headings(doc: DoclingDocument, rep: CleanReport) -> None:
    """Body paragraphs that start with clause numbers are really headings (sometimes merged
    with the first sentence of the clause). Split them out as proper headings."""
    for it in _items(doc):
        if type(it) is not TextItem or it.label not in (DocItemLabel.TEXT, DocItemLabel.PARAGRAPH):
            continue
        heads, body = split_leading_headings(it.text or "")
        if not heads:
            continue
        if not body and len(heads) == 1 and it.text.strip().endswith("."):
            continue                                   # a numbered sentence, not a heading
        for num, title in heads:                       # inserted in order, each before the paragraph
            doc.insert_heading(sibling=it, text=f"{num} {title}", level=num.count(".") + 1,
                               prov=it.prov[0] if it.prov else None, after=False)
            rep.promoted.append(f"{num} {title}")
        if body:
            it.text, it.orig = body, body
        else:
            doc.delete_items(node_items=[it])


# ------------------------------------------------------------ 5. TOC tables
def remove_toc_tables(doc: DoclingDocument, rep: CleanReport) -> None:
    drop = []
    for t in doc.tables:
        df = t.export_to_dataframe(doc=doc)
        if df.empty:
            continue
        last = [next((str(v).strip() for v in reversed(row) if str(v).strip()), "") for row in df.values.tolist()]
        if sum(bool(re.fullmatch(r"\d{1,4}", x)) for x in last) >= 0.6 * len(last):
            drop.append(t)
    rep.removed_toc_tables = len(drop)
    if drop:
        doc.delete_items(node_items=drop)


# --------------------------------------------- 6. split record tables -> rows
def extract_record_tables(doc: DoclingDocument, cfg: CleanConfig, rep: CleanReport) -> list[tuple[list[str], int | None]]:
    """Collect every table between the record section heading and its end, merge them into
    one list of rows, and delete them from the document (they are chunked separately)."""
    if not cfg.record_section:
        return []
    start, end = re.compile(cfg.record_section), re.compile(cfg.record_section_end or r"(?!)")
    inside, tables = False, []
    for it in _items(doc):
        if _is_heading(it):
            txt = it.text.strip()
            if start.search(txt):
                inside = True
            elif inside and end.search(txt):
                inside = False
        elif inside and isinstance(it, TableItem):
            tables.append(it)
    rows: list[tuple[list[str], int | None]] = []          # (cells, page number)
    for t in tables:
        df, page = t.export_to_dataframe(doc=doc), _page(t)
        # Docling sometimes promotes the first data row of a continued table to the header
        if not all(isinstance(c, int) for c in df.columns):
            rows.append(([str(c) for c in df.columns], page))
        rows += [([str(v) if v is not None else "" for v in r], page) for r in df.values.tolist()]
    rep.merged_tables = len(tables)
    if tables:
        doc.delete_items(node_items=tables)
    return rows


# --------------------------------------------------------------------- entry
def clean_document(doc: DoclingDocument, cfg: CleanConfig | None = None) -> tuple[CleanReport, list]:
    cfg = cfg or CleanConfig()
    rep = CleanReport()
    remove_front_matter(doc, cfg, rep)
    fix_hyphenation(doc, rep)
    remove_noise_headings(doc, cfg, rep)
    promote_missed_headings(doc, rep)
    fix_heading_levels(doc, rep)
    remove_toc_tables(doc, rep)
    record_rows = extract_record_tables(doc, cfg, rep)
    return rep, record_rows


# ------------------------------------------------- ISO 27001 Annex A records
SPILL = re.compile(r"(?:(?<=[.;:])\s+|^)Control\b")      # "Control" starting a sentence = start of this control's text


def missing_ids(controls: list[dict]) -> dict[str, list[str]]:
    """Gaps in the numbering per category (A.5.1 ... A.5.37): a cheap, powerful sanity check."""
    by_cat: dict[str, list[int]] = defaultdict(list)
    for c in controls:
        major, minor = c["id"][2:].split(".")
        by_cat[major].append(int(minor))
    return {f"A.{k}": [f"A.{k}.{n}" for n in range(1, max(v) + 1) if n not in v] for k, v in by_cat.items()
            if len(set(v)) != max(v)}


def iso_controls(rows: list[tuple[list[str], int | None]]) -> list[dict]:
    """Annex A rows -> one record per control.
    Category row:  ["5", "Organizational controls", ...]
    Control row:   ["5.1", "Policies for information security", "Control Information security policy ..."]
    Continuation:  ["", "", "...rest of a control text split by a page break"]"""
    controls, category = [], ""
    for r, page in rows:
        r = [dehyphenate(re.sub(r"\s+", " ", c).strip()) for c in r] + ["", "", ""]
        cid, name, text = r[0], r[1], r[2]
        # id merged into the name cell: ["", "5.7 Threat intelligence", ...] or ["5.7 Threat intelligence", "Control ...", ""]
        for i in (0, 1):
            m = re.fullmatch(r"(\d+\.\d+)\s+(.+)", r[i])
            if m and not re.fullmatch(r"\d+(\.\d+)?", cid):
                rest = [x for x in r[i + 1:3] if x]
                cid, name, text = m.group(1), m.group(2), " ".join(rest)
                break
        if re.fullmatch(r"\d+", cid):
            category = f"{cid} {name}".strip()
        elif re.fullmatch(r"\d+\.\d+", cid):
            # Wrapped text from the PREVIOUS control can land at the start of this row's cell:
            # "...shall be managed. Control Allocation of ..." -> give the prefix back to the previous control
            m = SPILL.search(text)
            if m and m.start() > 0:
                prefix, text = text[:m.start()].strip(), text[m.start():].strip()
                if controls and prefix:
                    controls[-1]["text"] = f'{controls[-1]["text"]} {prefix}'.strip()
            text = re.sub(r"^Control\s*", "", text)
            controls.append({"id": f"A.{cid}", "name": name, "category": category, "text": text, "pages": [page]})
        elif not cid and controls and (name or text):
            controls[-1]["text"] = (controls[-1]["text"] + " " + " ".join(x for x in (name, text) if x)).strip()
            if page not in controls[-1]["pages"]:
                controls[-1]["pages"].append(page)
    return controls