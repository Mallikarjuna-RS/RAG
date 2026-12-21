"""Evaluation with a failure taxonomy. Indexes the gold-set PDFs into a throw-away local index and measures:

Retrieval (per mode: dense, hybrid = BM25 + dense, hybrid + rerank)
  Hit@1, Hit@5, MRR@5 - is a chunk containing the gold evidence phrase among the top results?
  latency of search (+ rerank)

Answers (default mode), each question gets exactly one outcome, checked in this order:
  chunking_miss   the evidence phrase is not intact in ANY chunk (split or garbled while indexing)
  retrieval_miss  the evidence exists in a chunk, but that chunk is not in the top 5
  false_refusal   the right chunk was retrieved, but the model said it could not find the answer
  citation_error  the answer cites no source, or none of its cited sources holds the evidence
  incomplete      expected facts (keywords) are missing from the answer
  hallucination   the answer states numbers that appear in none of its sources, or it answered a
                  question the documents cannot answer
  correct         (or correct_refusal for unanswerable questions)
Schema drift: chunks whose stored layout lacks the current schema_version (optionally on the live index).

  python scripts/evaluate.py eval/gold_nist_csf.json=../NIST.CSWP.29.pdf eval/gold_pinn_paper.json=~/Downloads/paper.pdf
  options: --retrieval-only (no LLM calls)  --vision (read equations/figures too)  --live (schema check on Qdrant Cloud)
Writes eval/report.md and eval/results.json.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
try:                                                # read .env first, so the live index address is known
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass
LIVE_URL = os.environ.get("QDRANT_URL")
os.environ["QDRANT_URL"] = ""                      # evaluate in a throw-away local index
os.environ["QDRANT_PATH"] = tempfile.mkdtemp(prefix="docrag_eval_")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag import ingest, qa, store, vision          # noqa: E402
from rag.config import SCHEMA_VERSION, Settings    # noqa: E402
from rag.models import get_embeddings, get_llm, get_reranker, get_sparse  # noqa: E402

OWNER = "evaluator"
K = 5


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (s or "").lower()))


def numbers(s: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", s or ""))


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else 0


def first_hit(docs, evidence: str) -> int | None:
    e = norm(evidence)
    for i, d in enumerate(docs, 1):
        if e in norm(d.metadata.get("raw_text", "")):
            return i
    return None


def classify(q: dict, r: dict, chunk_ok: bool, rank: int | None) -> str:
    ans = r["answer"]
    refused = ans.startswith(qa.NOT_FOUND) or ans.startswith(qa.NO_ANSWER[:30])
    if q.get("answerable", True) is False:
        return "correct_refusal" if refused else "hallucination"
    if not chunk_ok:
        return "chunking_miss"
    if rank is None or rank > K:
        return "retrieval_miss"
    if refused:
        return "false_refusal"
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", ans)}
    srcs = {s["n"]: s["text"] for s in r["sources"]}
    if not cited or not any(norm(q["evidence"]) in norm(srcs.get(n, "")) for n in cited):
        return "citation_error"
    if not all(norm(k) in norm(ans) for k in q.get("keywords", [])):
        return "incomplete"
    src_numbers = (set().union(*(numbers(t) for t in srcs.values())) | numbers(q["question"])
                   | set().union(*(numbers(s.get("document", "")) for s in r["sources"])))  # file names, e.g. "...29.pdf"
    unsupported = {n for n in numbers(re.sub(r"\[\d+\]", "", ans)) - src_numbers if len(n) > 1 or "." in n}
    if unsupported:
        return "hallucination"
    return "correct"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if not args:
        sys.exit(__doc__)
    s = Settings()
    emb, model = get_embeddings(s)
    sparse = get_sparse(s) if s.retrieval_mode == "hybrid" else None
    from dataclasses import replace
    sparse = sparse or get_sparse(replace(s, retrieval_mode="hybrid"))
    reranker = get_reranker(replace(s, rerank=True))
    client = store.get_client(s)
    store.ensure_collections(client, s, model, len(emb.embed_query("dimension probe")))

    sets = []
    for a in args:
        gold_path, pdf_path = a.split("=", 1)
        gold = json.loads(Path(gold_path).read_text())
        pdf = Path(os.path.expanduser(pdf_path))
        reader = None
        if "--vision" in flags:
            def reader(p, d, sec, prog):
                return vision.describe_pdf(p, d, sec, s, progress=prog)
        t = time.time()
        info = ingest.ingest_pdf(client, s, emb, pdf.read_bytes(), pdf.name, OWNER, sparse=sparse, vision=reader)
        print(f"Indexed {pdf.name}: {info['chunks']} chunks in {time.time() - t:.0f} s")
        pts, _ = client.scroll(s.chunks_collection, scroll_filter=store._doc_chunks(info["doc_id"]), limit=2000,
                               with_payload=True)
        texts = [norm(p.payload["metadata"].get("raw_text", "")) for p in pts]
        sets.append((gold, info, texts))

    modes = {"dense": (None, None), "hybrid": (sparse, None), "hybrid + rerank": (sparse, reranker)}
    retrieval, rows = {}, []
    for mode, (sp, rr) in modes.items():
        hits1 = hits5 = rr_sum = 0
        lat, n = [], 0
        for gold, info, texts in sets:
            for q in gold["questions"]:
                if q.get("answerable", True) is False:
                    continue
                docs, m = qa.retrieve(client, s, emb, q["question"], OWNER, [info["doc_id"]], sp, rr, k=K)
                rank = first_hit(docs, q["evidence"])
                n += 1
                hits1 += rank == 1
                hits5 += rank is not None
                rr_sum += 1 / rank if rank else 0
                lat.append(m["retrieve_ms"] + m["rerank_ms"])
        retrieval[mode] = {"hit@1": hits1 / n, "hit@5": hits5 / n, "mrr@5": rr_sum / n,
                           "ms_mean": statistics.mean(lat), "ms_p95": p95(lat), "questions": n}
        print(f"{mode:16} Hit@1 {pct(hits1 / n)}  Hit@5 {pct(hits5 / n)}  MRR {rr_sum / n:.3f}  "
              f"search {statistics.mean(lat):.0f} ms")

    best_sp, best_rr = modes["hybrid + rerank"]
    if "--retrieval-only" not in flags:
        llm = get_llm(s)
        jobs = [(gold, info, texts, q) for gold, info, texts in sets for q in gold["questions"]]

        def run(job):
            gold, info, texts, q = job
            docs, _ = qa.retrieve(client, s, emb, q["question"], OWNER, [info["doc_id"]], best_sp, best_rr, k=K)
            rank = first_hit(docs, q["evidence"]) if q.get("answerable", True) else None
            chunk_ok = q.get("answerable", True) and norm(q["evidence"]) in "\n".join(texts)
            try:
                r = qa.answer(client, s, emb, llm, q["question"], OWNER, [info["doc_id"]], sparse=best_sp,
                              reranker=best_rr, fingerprint=f"eval-{time.time()}")
            except Exception as e:  # noqa: BLE001
                r = {"answer": f"ERROR {type(e).__name__}", "sources": [], "metrics": {}}
            outcome = "error" if r["answer"].startswith("ERROR") else classify(q, r, bool(chunk_ok), rank)
            return {"document": gold["document"], "id": q["id"], "question": q["question"], "outcome": outcome,
                    "rank": rank, "answer": r["answer"], "metrics": r.get("metrics", {})}

        with ThreadPoolExecutor(4) as pool:
            for row in pool.map(run, jobs):
                rows.append(row)
                print(f"  {row['id']:4} {row['outcome']:16} {row['question'][:60]}")

    pts, _ = client.scroll(s.chunks_collection, limit=10_000, with_payload=True)
    drift_local = sum(p.payload["metadata"].get("schema_version") != SCHEMA_VERSION for p in pts)
    drift_live = None
    if "--live" in flags and LIVE_URL:
        from qdrant_client import QdrantClient
        live = QdrantClient(url=LIVE_URL, api_key=s.qdrant_api_key, timeout=60, check_compatibility=False)
        lp, _ = live.scroll(s.chunks_collection, limit=10_000, with_payload=["metadata.schema_version"])
        drift_live = (sum((p.payload.get("metadata") or {}).get("schema_version") != SCHEMA_VERSION for p in lp), len(lp))

    write_report(s, retrieval, rows, drift_local, drift_live, sets)


def write_report(s, retrieval, rows, drift_local, drift_live, sets) -> None:
    out = ROOT / "eval"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps({"retrieval": retrieval, "answers": rows}, indent=2,
                                                  ensure_ascii=False))
    L = [f"# DocRAG evaluation ({time.strftime('%Y-%m-%d')})", "",
         f"Embeddings: `{s.local_embed_model if s.embed_provider == 'local' else s.embed_model}` · BM25: "
         f"`{s.sparse_model}` · reranker: `{s.rerank_model}` · LLM: `{s.chat_model}` · top-{K}", "",
         "Gold sets: " + "; ".join(f"{g['document']} ({len(g['questions'])} questions, "
                                   f"{sum(q.get('answerable', True) is False for q in g['questions'])} unanswerable)"
                                   for g, _, _ in sets), "",
         "## Retrieval", "", "| Mode | Hit@1 | Hit@5 | MRR@5 | Search latency (mean / p95) |", "|---|---|---|---|---|"]
    for mode, r in retrieval.items():
        L.append(f"| {mode} | {pct(r['hit@1'])} | {pct(r['hit@5'])} | {r['mrr@5']:.3f} | "
                 f"{r['ms_mean']:.0f} / {r['ms_p95']:.0f} ms |")
    if rows:
        cats = ["correct", "correct_refusal", "chunking_miss", "retrieval_miss", "false_refusal", "citation_error",
                "incomplete", "hallucination", "error"]
        n = len(rows)
        L += ["", "## Answers: error taxonomy (hybrid + rerank)", "", "| Outcome | Count | Rate |", "|---|---|---|"]
        for c in cats:
            k = sum(r["outcome"] == c for r in rows)
            if k or c in ("chunking_miss", "retrieval_miss", "hallucination"):
                L.append(f"| {c} | {k} | {pct(k / n)} |")
        answered = [r for r in rows if r["metrics"] and not r["metrics"].get("cached")]
        tot = [r["metrics"].get("total_ms", 0) / 1000 for r in answered]
        toks = [(r["metrics"].get("input_tokens") or 0) + (r["metrics"].get("output_tokens") or 0) for r in answered]
        unans = [r for r in rows if r["outcome"] in ("correct_refusal", "hallucination") and r["rank"] is None]
        L += ["", f"Hallucination rate on unanswerable questions: "
                  f"{pct(sum(r['outcome'] == 'hallucination' for r in unans) / max(1, len(unans)))}",
              "", "## Latency and cost", "",
              f"Answer time: median {statistics.median(tot):.1f} s, p95 {p95(tot):.1f} s" if tot else "",
              f"LLM tokens per answer: mean {statistics.mean(toks):,.0f}" if toks and any(toks) else ""]
        L += ["", "## Failures", "", "| Doc | Id | Outcome | Question |", "|---|---|---|---|"]
        for r in rows:
            if r["outcome"] not in ("correct", "correct_refusal"):
                L.append(f"| {r['document'][:24]} | {r['id']} | {r['outcome']} | {r['question']} |")
    L += ["", "## Schema drift", "",
          f"Evaluation index: {drift_local} chunks without schema v{SCHEMA_VERSION}."]
    if drift_live:
        L.append(f"Live index: {drift_live[0]} of {drift_live[1]} chunks without schema v{SCHEMA_VERSION} "
                 f"(indexed before versioning; re-index to fix).")
    (out / "report.md").write_text("\n".join(x for x in L if x is not None) + "\n")
    print(f"\nWrote {out / 'report.md'} and {out / 'results.json'}")


if __name__ == "__main__":
    main()
