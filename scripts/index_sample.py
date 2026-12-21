"""Index the public sample document (visible to every visitor). Run once, locally.

  python scripts/index_sample.py NIST.CSWP.29.pdf "NIST Cybersecurity Framework 2.0"
  python scripts/index_sample.py --chunks backend/chunks/x.jsonl "Name"   # Docling-quality chunks from backend/

Reads NVIDIA_API_KEY, QDRANT_URL, QDRANT_API_KEY from .env. Re-running replaces the sample.
The page limit for visitors does not apply here.
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import ingest, store                      # noqa: E402
from rag.config import PUBLIC, Settings            # noqa: E402
from rag.models import get_embeddings, get_sparse  # noqa: E402
from rag import vision                             # noqa: E402


def main() -> None:
    args = [a for a in sys.argv[1:] if a not in ("--chunks", "--no-vision")]
    if len(args) != 2:
        sys.exit(__doc__)
    path, name = args
    s = replace(Settings(), max_pages=10_000, max_mb=500)
    emb, model = get_embeddings(s)
    sparse = get_sparse(s)
    client = store.get_client(s)
    store.ensure_collections(client, s, model, len(emb.embed_query("dimension probe")))
    for d in store.list_documents(client, s, PUBLIC):          # replace an earlier copy of the same sample
        if d["owner"] == PUBLIC and d["name"] == name:
            store.delete_chunks(client, s, d["doc_id"])
            store.unregister(client, s, d["doc_id"])      # also drop the old entry from the document list
    if "--chunks" in sys.argv:
        info = ingest.ingest_chunk_file(client, s, emb, path, name, PUBLIC, sparse=sparse)
    else:
        reader = None
        if s.vision and "--no-vision" not in sys.argv:
            def reader(pdf, doc_id, sections, progress):
                return vision.describe_pdf(pdf, doc_id, sections, s, progress=progress)
        info = ingest.ingest_pdf(client, s, emb, Path(path).read_bytes(), name, PUBLIC,
                                 progress=lambda st, f: print(f"\r{st}: {f:.0%}   ", end="", flush=True),
                                 sparse=sparse, vision=reader)
    print(f"\nIndexed sample '{name}': {info['pages']} pages, {info['chunks']} chunks ({info['tables']} tables, "
          f"{info.get('equations', 0)} equations, {info.get('figures', 0)} figures)")
    print(f"Store: {s.qdrant_url or s.qdrant_path} | collection: {s.chunks_collection}")


if __name__ == "__main__":
    main()
