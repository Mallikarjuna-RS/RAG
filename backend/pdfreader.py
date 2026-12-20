"""Lesson 2: parse -> clean -> chunk a PDF with Docling, producing RAG-ready chunks.

Usage:
    python pdfreader.py <pdf> [--no-ocr] [--math] [--raw] [--fresh] [--iso-controls | --no-iso-controls]

    --no-ocr            skip OCR (much faster for digital PDFs)
    --math              equations -> LaTeX (slow)
    --raw               skip the cleaning step (to compare before/after)
    --fresh             ignore the cached parse and convert the PDF again
    --iso-controls      rebuild ISO 27001 Annex A tables as one chunk per control
                        (on automatically when the file name contains "27001", off otherwise)

Outputs (one set per PDF, so several PDFs can live side by side):
    parsed/<doc_id>.md      cleaned document as Markdown (inspect it)
    chunks/<doc_id>.jsonl   one chunk per line, ready for indexing.py
Needs docclean.py in the same folder.
"""
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import HeadingHierarchyOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItemLabel, SectionHeaderItem, TitleItem

from docling_core.types.doc import DoclingDocument

from docclean import CleanConfig, clean_document, iso_controls, missing_ids

TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # proxy for the NVIDIA embedder's tokenizer
MAX_TOKENS = 400


# ----------------------------------------------------------------- parsing
def build_converter(enable_math: bool, enable_ocr: bool) -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = enable_ocr
    opts.do_table_structure = True
    opts.table_structure_options.do_cell_matching = True
    opts.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)
    opts.do_formula_enrichment = enable_math
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


# ------------------------------------------------------------ chunk helpers
def chunk_pages(chunk) -> list[int]:
    meta = getattr(chunk, "meta", None)
    return sorted({p.page_no for it in getattr(meta, "doc_items", None) or [] for p in (getattr(it, "prov", None) or [])})


def chunk_headings(chunk) -> list[str]:
    return list(getattr(getattr(chunk, "meta", None), "headings", None) or [])


def chunk_kind(chunk) -> str:
    labels = {getattr(it, "label", None) for it in getattr(getattr(chunk, "meta", None), "doc_items", None) or []}
    return "table" if DocItemLabel.TABLE in labels else "text"


def slug(text: str, max_len: int = 60) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")[:max_len] or "root"


def make_record(chunk_id, doc_id, kind, headings, pages, ctx, raw, tokenizer) -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "kind": kind,
        "headings": headings,
        "pages": pages,
        "n_tokens": tokenizer.count_tokens(ctx),
        "sha1": hashlib.sha1(ctx.encode("utf-8")).hexdigest()[:12],
        "contextualized_text": ctx,      # embedded in Lesson 3
        "raw_text": raw,                 # shown to the LLM / in citations
    }


def build_records(doc, chunker, tokenizer, doc_id: str, controls: list[dict]) -> list[dict]:
    """Chunk IDs are STRUCTURAL, not positional:
         text    -> <doc>:<last heading slug>:<n-th chunk within that section>
         control -> <doc>:<control id>
       so inserting or editing one chunk changes only the IDs in its own section."""
    records, per_section = [], Counter()
    for ch in chunker.chunk(dl_doc=doc):
        heads = chunk_headings(ch)
        section = slug(heads[-1]) if heads else "root"
        cid = f"{doc_id}:{section}:{per_section[section]}"
        per_section[section] += 1
        records.append(make_record(cid, doc_id, chunk_kind(ch), heads, chunk_pages(ch),
                                   chunker.contextualize(ch), ch.text, tokenizer))
    # one chunk per Annex A control: the unit people actually ask about
    for c in controls:
        headings = ["Annex A", c["category"], f"{c['id']} {c['name']}"]
        raw = f"Control {c['id']} ({c['name']}): {c['text']}"
        ctx = "\n".join(headings) + "\n" + raw
        records.append(make_record(f"{doc_id}:{c['id']}", doc_id, "control", headings,
                                   [p for p in c["pages"] if p], ctx, raw, tokenizer))
    dupes = [k for k, n in Counter(r["chunk_id"] for r in records).items() if n > 1]
    if dupes:
        raise ValueError(f"duplicate chunk ids: {dupes[:5]}")
    return records


# ------------------------------------------------------------ inspection
def print_headings(doc) -> None:
    print("\n=== HEADINGS ===")
    for item, _ in doc.iterate_items():
        if isinstance(item, (TitleItem, SectionHeaderItem)):
            level = getattr(item, "level", 0)
            page = item.prov[0].page_no if item.prov else "?"
            print(f"p{page:<3} L{level} " + "    " * max(level - 1, 0) + item.text)


def print_clean_report(rep, controls) -> None:
    print("\n=== CLEANING REPORT ===")
    print(f"front matter removed: pages {rep.front_matter_pages or 'none'}")
    print(f"noise headings removed: {rep.removed_headings or 'none'}")
    print(f"headings re-levelled: {len(rep.relevelled)}", *[f"\n   {x}" for x in rep.relevelled[:10]])
    print(f"missed headings promoted: {rep.promoted or 'none'}")
    print(f"TOC tables removed: {rep.removed_toc_tables}")
    print(f"line-break hyphens repaired: {rep.dehyphenated} text items")
    print(f"record tables merged: {rep.merged_tables} -> {len(controls)} controls")
    if controls:
        for cat, n in Counter(c["category"] for c in controls).items():
            print(f"   {cat}: {n}")
        gaps = missing_ids(controls)
        print(f"numbering gaps: {gaps or 'none'}" + ("  <- run: python debug_doc.py <pdf> --controls" if gaps else ""))


def print_chunk_report(records: list[dict]) -> None:
    toks = [r["n_tokens"] for r in records]
    kinds = Counter(r["kind"] for r in records)
    print("\n=== CHUNK QUALITY REPORT ===")
    print(f"chunks: {len(records)}  {dict(kinds)}")
    print(f"tokens/chunk: min {min(toks)} | median {statistics.median(toks):.0f} | max {max(toks)}  (limit {MAX_TOKENS})")
    print(f"over the limit: {sum(t > MAX_TOKENS for t in toks)} | no heading: {sum(not r['headings'] for r in records)}"
          f" | very short (<20 tokens): {sum(t < 20 for t in toks)}")
    for kind in ("table", "control"):
        sample = next((r for r in records if r["kind"] == kind), None)
        if sample:
            print(f"\nsample {kind} chunk:\n{sample['contextualized_text'][:500]}")


# --------------------------------------------------------------------- main
def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        sys.exit(f"File not found: {pdf_path}")

    enable_ocr, enable_math, raw = "--no-ocr" not in sys.argv, "--math" in sys.argv, "--raw" in sys.argv
    cache = pdf_path.with_suffix(".docling.json")          # parse once, reuse while you iterate on cleaning
    t0 = time.time()
    if cache.exists() and cache.stat().st_mtime > pdf_path.stat().st_mtime and "--fresh" not in sys.argv:
        doc = DoclingDocument.load_from_json(cache)
        print(f"Loaded cached parse {cache.name} in {time.time() - t0:.1f} s (use --fresh to re-parse)")
    else:
        doc = build_converter(enable_math, enable_ocr).convert(str(pdf_path)).document
        doc.save_as_json(cache)
        print(f"Converted {pdf_path.name} in {time.time() - t0:.1f} s (ocr={enable_ocr}, math={enable_math})")

    doc_id = re.sub(r"[^A-Za-z0-9_-]", "_", pdf_path.stem)[:40]
    iso = ("27001" in pdf_path.name or "--iso-controls" in sys.argv) and "--no-iso-controls" not in sys.argv
    controls = []
    if not raw:
        # Annex A table rebuilding REMOVES those tables from the document, so only do it for ISO 27001
        cfg = CleanConfig() if iso else CleanConfig(record_section=None)
        rep, rows = clean_document(doc, cfg)
        controls = iso_controls(rows)
        print(f"\nISO 27001 Annex A control extraction: {'ON' if iso else 'OFF'}")
        print_clean_report(rep, controls)

    md_text = doc.export_to_markdown()
    Path("parsed").mkdir(exist_ok=True)
    md_path = Path("parsed") / f"{doc_id}.md"
    md_path.write_text(md_text, encoding="utf-8")
    print_headings(doc)

    tokenizer = HuggingFaceTokenizer.from_pretrained(model_name=TOKENIZER_MODEL, max_tokens=MAX_TOKENS)
    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True, repeat_table_header=True)
    records = build_records(doc, chunker, tokenizer, doc_id, controls)
    if not records:
        sys.exit("No chunks produced: the PDF may be empty or image-only (try without --no-ocr).")

    Path("chunks").mkdir(exist_ok=True)
    out = Path("chunks") / f"{doc_id}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print_chunk_report(records)
    print(f"\nSaved {md_path} ({len(md_text):,} chars) and {out} ({len(records)} chunks)")
    print(f"Next: python indexing.py {out}")


if __name__ == "__main__":
    main()