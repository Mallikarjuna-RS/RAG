"""End-to-end test of the full pipeline on one PDF, in a temporary local index (nothing is sent to Qdrant Cloud).

  python scripts/try_pdf.py path/to/paper.pdf ["question 1" "question 2" ...]

Uses NVIDIA_API_KEY from .env for the vision model and the answering model. Prints what was indexed
(sections, tables, equations as LaTeX, figures), then answers each question with its sources, and writes
everything to try_pdf_result.json.
"""
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["QDRANT_URL"] = ""                      # force a throw-away local index
os.environ["QDRANT_PATH"] = tempfile.mkdtemp(prefix="docrag_try_")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import ingest, qa, store, vision          # noqa: E402
from rag.config import Settings                    # noqa: E402
from rag.models import get_embeddings, get_llm, get_reranker, get_sparse  # noqa: E402

DEFAULT_QUESTIONS = [
    "What are the governing equations of the model? Show them.",
    "What boundary conditions are used?",
    "What loss function is used to train the network?",
    "What do the figures show about electrode fouling?",
    "Which kinetic mechanisms does the model cover?",
]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pdf = Path(sys.argv[1])
    questions = sys.argv[2:] or DEFAULT_QUESTIONS
    s = Settings()
    if not s.nvidia_api_key:
        sys.exit("NVIDIA_API_KEY is missing from .env")
    print(f"Retrieval: {s.retrieval_mode} | vision models: {', '.join(s.vision_models)}")
    t = time.time()
    emb, model = get_embeddings(s)
    sparse = get_sparse(s)
    client = store.get_client(s)
    store.ensure_collections(client, s, model, len(emb.embed_query("dimension probe")))
    print(f"Models ready in {time.time() - t:.0f} s")

    def reader(path, doc_id, sections, progress):
        return vision.describe_pdf(path, doc_id, sections, s, progress=progress)

    def show(stage, frac):
        print(f"\r  {stage}: {frac:.0%}        ", end="", flush=True)

    t = time.time()
    info = ingest.ingest_pdf(client, s, emb, pdf.read_bytes(), pdf.name, "tester", progress=show,
                             sparse=sparse, vision=reader)
    print(f"\nIndexed in {time.time() - t:.0f} s: {info['pages']} pages, {info['chunks']} chunks "
          f"({info['tables']} tables, {info.get('equations', 0)} equations, {info.get('figures', 0)} figures)")
    print(f"Vision: {info.get('vision_pages', 0)} pages read by {info.get('vision_model')}, "
          f"{info.get('vision_failed', 0)} page parts failed")
    if info.get("vision_error"):
        print(f"Vision error: {info['vision_error']}")

    pts, _ = client.scroll(s.chunks_collection, limit=500, with_payload=True)
    eqs = [p.payload["metadata"] for p in pts if p.payload["metadata"].get("kind") == "equation"]
    figs = [p.payload["metadata"] for p in pts if p.payload["metadata"].get("kind") == "figure"]
    print("\n=== Equations (first 6) ===")
    for m in sorted(eqs, key=lambda m: m["pages"])[:6]:
        print(f"p{m['pages']}: {m['raw_text']}\n")
    print("=== Figures (first 4) ===")
    for m in sorted(figs, key=lambda m: m["pages"])[:4]:
        print(f"p{m['pages']}: {m['raw_text'][:300]}\n")

    llm = get_llm(s)
    reranker = get_reranker(s)
    results = []
    for q in questions:
        t = time.time()
        try:
            r = qa.answer(client, s, emb, llm, q, "tester", sparse=sparse, reranker=reranker)
        except Exception as e:  # noqa: BLE001 - keep going so one slow answer does not hide the rest
            print(f"\n=== Q: {q}\nFAILED: {type(e).__name__}: {str(e)[:200]}")
            continue
        secs = time.time() - t
        print(f"\n=== Q: {q}  ({secs:.0f} s)\n{r['answer']}\nSources: " +
              "; ".join(f"[{x['n']}] {x['kind']} p{x['pages']} {x['section'][:40]}" for x in r["sources"]))
        results.append({"question": q, "seconds": round(secs, 1), **r})
    out = {"info": info, "equations": eqs, "figures": figs, "answers": results}
    Path("try_pdf_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\nSaved try_pdf_result.json")


if __name__ == "__main__":
    main()
