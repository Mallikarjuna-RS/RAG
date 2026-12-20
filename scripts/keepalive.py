"""Run by GitHub Actions every 3 days: deletes expired uploads and keeps the free Qdrant cluster active
(free clusters are suspended after a week without use). Needs QDRANT_URL and QDRANT_API_KEY."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import store                 # noqa: E402
from rag.config import PUBLIC, Settings  # noqa: E402

s = Settings()
client = store.get_client(s)
removed = store.cleanup_expired(client, s)
docs = store.list_documents(client, s, PUBLIC)
print(f"expired uploads removed: {removed} | sample documents: {[d['name'] for d in docs]} | "
      f"chunks stored: {client.count(s.chunks_collection).count}")
