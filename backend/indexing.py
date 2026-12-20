"""Lesson 3a: embed chunks with NVIDIA and store them in Qdrant (incrementally, many documents).

Usage:  python indexing.py                     # index every file in chunks/  (one file per PDF)
        python indexing.py chunks/mydoc.jsonl  # index just one document
        python indexing.py --remove mydoc      # delete one document from the index
        python indexing.py --rebuild           # wipe the collection and re-embed everything

Several PDFs live in ONE collection; each chunk carries its doc_id. Re-indexing one document
never touches the others.
Set QDRANT_URL (e.g. http://localhost:6333) in .env to use a Qdrant server instead of the
local folder: needed only for very large collections (tens of thousands of chunks).

Production ideas in this file:
  * stable point IDs (uuid5 of chunk_id)  -> re-running never duplicates
  * content hash (sha1) per chunk          -> only new/changed chunks are re-embedded (saves API calls)
  * stale-chunk deletion                   -> chunks that disappeared from the PDF leave the index
  * manifest with model + dimension        -> refuses to mix vectors from different embedding models
  * batching + retry with backoff          -> survives rate limits and network blips
"""
import json
import os
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PayloadSchemaType, VectorParams
from langchain_qdrant import QdrantVectorStore

load_dotenv()
EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
QDRANT_PATH = "qdrant_data"          # local on-disk database (same API as a Qdrant server)
QDRANT_URL = os.getenv("QDRANT_URL")  # optional: Qdrant server for very large collections
COLLECTION = os.getenv("QDRANT_COLLECTION", "iso27001")
CHUNKS_DIR = Path("chunks")
MANIFEST = Path(QDRANT_PATH) / f"{COLLECTION}.manifest.json"
BATCH = 32


def get_embeddings():
    if os.getenv("FAKE_EMBED") == "1":               # offline testing only
        from fake_embed import FakeEmbeddings
        return FakeEmbeddings(), "fake-hash-512"
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
    return NVIDIAEmbeddings(model=EMBED_MODEL, truncate="END"), EMBED_MODEL


def get_client() -> QdrantClient:
    """One place that decides local folder vs server, used by indexing, answer.py and api.py."""
    return QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path=QDRANT_PATH)


def doc_filter(doc_ids) -> Filter:
    return Filter(must=[FieldCondition(key="metadata.doc_id", match=MatchAny(any=list(doc_ids)))])


def chunk_files(args) -> list[Path]:
    files = [Path(a) for a in args if not a.startswith("--")]
    if files:
        return files
    if CHUNKS_DIR.is_dir() and any(CHUNKS_DIR.glob("*.jsonl")):
        return sorted(CHUNKS_DIR.glob("*.jsonl"))
    return [Path("chunks.jsonl")]                  # old single-document layout


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def with_retry(fn, attempts=4):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == attempts - 1:
                raise
            wait = 2 ** i
            print(f"   retry {i + 1}/{attempts - 1} in {wait}s ({type(e).__name__}: {str(e)[:80]})")
            time.sleep(wait)


def main() -> None:
    client = get_client()
    try:
        if "--remove" in sys.argv:                                     # delete one document
            doc = sys.argv[sys.argv.index("--remove") + 1]
            before = client.count(COLLECTION).count
            client.delete(COLLECTION, points_selector=doc_filter([doc]))
            print(f"Removed '{doc}': {before - client.count(COLLECTION).count} chunks deleted")
            return
        index(client, chunk_files(sys.argv[1:]))
    finally:
        client.close()


def index(client: QdrantClient, files: list[Path]) -> None:
    records = []
    for f in files:
        records += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        sys.exit(f"No chunks found in {[str(f) for f in files]}. Run pdfreader.py first.")
    dupes = [k for k, n in Counter(r["chunk_id"] for r in records).items() if n > 1]
    if dupes:
        sys.exit(f"Duplicate chunk_ids across files (two PDFs with the same name?): {dupes[:3]}")
    doc_ids = sorted({r["doc_id"] for r in records})
    emb, model_name = get_embeddings()

    # ---- collection + manifest guard -------------------------------------------
    if "--rebuild" in sys.argv and client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
        MANIFEST.unlink(missing_ok=True)
    dim = len(with_retry(lambda: emb.embed_query("dimension probe")))
    if client.collection_exists(COLLECTION):
        m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        if m.get("model") != model_name or m.get("dim") != dim:
            sys.exit(f"Index was built with {m.get('model')} ({m.get('dim')}-d) but current model is "
                     f"{model_name} ({dim}-d). Run with --rebuild.")
    else:
        client.create_collection(COLLECTION, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps({"model": model_name, "dim": dim}))
    if QDRANT_URL:   # a payload index makes per-document filters fast on a server
        client.create_payload_index(COLLECTION, "metadata.doc_id", PayloadSchemaType.KEYWORD)
    store = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=emb)

    # ---- incremental, scoped to THESE documents only ---------------------------
    wanted = {point_id(r["chunk_id"]): r for r in records}
    existing, offset = {}, None
    while True:
        pts, offset = client.scroll(COLLECTION, scroll_filter=doc_filter(doc_ids), limit=256, offset=offset,
                                    with_payload=True, with_vectors=False)
        existing.update({str(p.id): p.payload.get("metadata", {}).get("sha1") for p in pts})
        if offset is None:
            break
    todo = [r for pid, r in wanted.items() if existing.get(pid) != r["sha1"]]
    stale = [pid for pid in existing if pid not in wanted]          # only chunks of THESE documents

    # ---- embed + upsert in batches ---------------------------------------------
    t0 = time.time()
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        with_retry(lambda: store.add_texts(
            texts=[r["contextualized_text"] for r in batch],                       # what gets embedded
            metadatas=[{k: v for k, v in r.items() if k != "contextualized_text"} for r in batch],
            ids=[point_id(r["chunk_id"]) for r in batch]))
        print(f"   embedded {min(i + BATCH, len(todo))}/{len(todo)}")
    if stale:
        client.delete(COLLECTION, points_selector=stale)

    print(f"\nModel: {model_name} | dimension: {dim} | store: {QDRANT_URL or QDRANT_PATH}")
    print(f"Documents indexed now: {', '.join(doc_ids)}")
    print(f"New/changed: {len(todo)} | unchanged (skipped): {len(records) - len(todo)} | stale removed: {len(stale)}")
    for d in doc_ids:
        n_index = client.count(COLLECTION, count_filter=doc_filter([d])).count
        n_file = sum(r["doc_id"] == d for r in records)
        flag = "" if n_index == n_file else "   <-- MISMATCH, investigate"
        print(f"   {d:<40} {n_index:>6} vectors  ({n_file} chunks in file){flag}")
    print(f"Collection '{COLLECTION}' holds {client.count(COLLECTION).count} vectors in total "
          f"({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()