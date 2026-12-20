"""Find out WHY something went missing, instead of guessing.

Usage:  python debug_doc.py iso27001.pdf "9.2"        # where did text containing "9.2" end up?
        python debug_doc.py iso27001.pdf --controls   # which Annex A controls are missing, and the rows around the gap

Parses once and caches the result as <name>.docling.json (re-runs take ~1 s).
"""
import re
import sys
from pathlib import Path

from docling_core.types.doc import DoclingDocument, TableItem

from docclean import CleanConfig, clean_document, iso_controls, missing_ids


def load(pdf: Path) -> DoclingDocument:
    cache = pdf.with_suffix(".docling.json")
    if cache.exists() and cache.stat().st_mtime > pdf.stat().st_mtime:
        return DoclingDocument.load_from_json(cache)
    from pdfreader import build_converter
    doc = build_converter(enable_math=False, enable_ocr=False).convert(str(pdf)).document
    doc.save_as_json(cache)
    return doc


def find_text(doc: DoclingDocument, needle: str) -> None:
    print(f'=== items containing "{needle}" (before cleaning) ===')
    for item, level in doc.iterate_items():
        text = getattr(item, "text", "") or ""
        if needle in text:
            page = item.prov[0].page_no if getattr(item, "prov", None) else "?"
            print(f"p{page:<3} {type(item).__name__:<18} label={getattr(item, 'label', '')!s:<16} "
                  f"level={getattr(item, 'level', '-')}  {text[:110]!r}")
        if isinstance(item, TableItem):
            for row in item.export_to_dataframe(doc=doc).values.tolist():
                if any(needle in str(c) for c in row):
                    print(f"     inside a TABLE on p{item.prov[0].page_no}: {[str(c)[:40] for c in row]}")


def check_controls(doc: DoclingDocument) -> None:
    _, rows = clean_document(doc, CleanConfig())
    ctrls = iso_controls(rows)
    gaps = missing_ids(ctrls)
    print(f"=== {len(ctrls)} controls parsed; gaps: {gaps or 'none'} ===")
    for cat, ids in gaps.items():
        for cid in ids:
            major, minor = cid[2:].split(".")
            before = f"{major}.{int(minor) - 1}"
            print(f"\n--- rows between {cat}.{int(minor) - 1} and {cid} (raw cells) ---")
            show = False
            for cells, page in rows:
                c0 = re.sub(r"\s+", " ", cells[0]).strip() if cells else ""
                if c0 == before:
                    show = True
                if show:
                    print(f"p{page}: {[re.sub(r'\s+', ' ', c)[:60] for c in cells]}")
                if show and re.fullmatch(rf"{major}\.{int(minor) + 1}", c0):
                    break
    long = sorted(ctrls, key=lambda c: -len(c["text"]))[:3]
    print("\nlongest control texts (a swallowed control shows up here):")
    for c in long:
        print(f"  {c['id']} ({len(c['text'])} chars): ...{c['text'][-160:]}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    d = load(Path(sys.argv[1]))
    if sys.argv[2] == "--controls":
        check_controls(d)
    else:
        find_text(d, sys.argv[2])