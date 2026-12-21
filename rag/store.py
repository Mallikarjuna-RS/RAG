"""Qdrant storage for many documents and many visitors.

Two collections:
  chunks    : one point per chunk (vector + metadata: doc_id, owner, doc_name, headings, pages, ...)
  documents : one small point per document (the list shown in the sidebar)

Privacy: every chunk carries an `owner`. Searches are always filtered to the visitor's own
documents plus the shared sample (owner = "public"), so visitors never see each other's uploads.
Uploads expire after `ttl_hours` and are deleted by cleanup_expired().
"""
from __future__ import annotations

import time
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, MatchAny, MatchValue, Modifier,
                                  PayloadSchemaType, PointStruct, Range, SparseVectorParams, VectorParams)

from .config import PUBLIC, SCHEMA_VERSION, Settings

DENSE, SPARSE = "dense", "sparse"          # vector names inside each chunk point


def manifest_id(s: Settings) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"docrag:manifest:{s.chunks_collection}"))


def get_client(s: Settings) -> QdrantClient:
    if s.qdrant_url:
        # langchain-qdrant pins qdrant-client 1.15; the basic calls used here work on newer servers
        return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=60, check_compatibility=False)
    return QdrantClient(path=s.qdrant_path)          # local folder (development / tests)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def ensure_collections(client: QdrantClient, s: Settings, model_name: str, dim: int) -> None:
    """Create both collections on first run; refuse to mix vectors from a different embedding model.

    Every chunk point has a named dense vector and a named BM25 sparse vector (IDF computed by Qdrant),
    so the same collection serves dense-only and hybrid search."""
    if not client.collection_exists(s.chunks_collection):
        client.create_collection(s.chunks_collection,
                                 vectors_config={DENSE: VectorParams(size=dim, distance=Distance.COSINE)},
                                 sparse_vectors_config={SPARSE: SparseVectorParams(modifier=Modifier.IDF)})
    if not client.collection_exists(s.registry_collection):
        client.create_collection(s.registry_collection, vectors_config=VectorParams(size=1, distance=Distance.DOT))
    # Qdrant Cloud refuses filters on un-indexed fields, so index every field we filter on
    for coll, key, typ in [(s.chunks_collection, "metadata.owner", PayloadSchemaType.KEYWORD),
                           (s.chunks_collection, "metadata.doc_id", PayloadSchemaType.KEYWORD),
                           (s.chunks_collection, "metadata.uploaded_at", PayloadSchemaType.FLOAT),
                           (s.chunks_collection, "metadata.access", PayloadSchemaType.KEYWORD),
                           (s.registry_collection, "access", PayloadSchemaType.KEYWORD),
                           (s.registry_collection, "owner", PayloadSchemaType.KEYWORD),
                           (s.registry_collection, "doc_id", PayloadSchemaType.KEYWORD),
                           (s.registry_collection, "kind", PayloadSchemaType.KEYWORD),
                           (s.registry_collection, "uploaded_at", PayloadSchemaType.FLOAT)]:
        try:
            client.create_payload_index(coll, key, typ)
        except Exception:  # noqa: BLE001 - already exists, or local mode (indexes not needed there)
            pass
    mid = manifest_id(s)
    found = client.retrieve(s.registry_collection, [mid], with_payload=True)
    if not found:
        client.upsert(s.registry_collection, [PointStruct(id=mid, vector=[0.0], payload={
            "kind": "manifest", "collection": s.chunks_collection, "model": model_name, "dim": dim,
            "schema": SCHEMA_VERSION})])
        return
    m = found[0].payload
    if (m.get("model"), m.get("dim")) != (model_name, dim):
        raise RuntimeError(f"Index was built with {m.get('model')} but the app uses {model_name}. "
                           f"Use the same embedding model, or a new QDRANT_COLLECTION name.")
    check_schema(client, s, m)


class SchemaDriftError(RuntimeError):
    pass


def check_schema(client: QdrantClient, s: Settings, manifest: dict) -> None:
    """Schema drift guard. The stored data layout is versioned; the app refuses data written in a newer
    layout it does not understand, and records the version on indexes created before versioning existed
    (version 2 is the first layout with named dense + sparse vectors, which ensure_collections creates)."""
    version = manifest.get("schema")
    if version is None:
        client.set_payload(s.registry_collection, {"schema": SCHEMA_VERSION}, points=[manifest_id(s)])
    elif version > SCHEMA_VERSION:
        raise SchemaDriftError(f"The index uses data layout v{version}, newer than this app (v{SCHEMA_VERSION}). "
                               f"Update the app, or point QDRANT_COLLECTION at a new collection.")
    elif version < SCHEMA_VERSION:
        raise SchemaDriftError(f"The index uses old data layout v{version}; this app needs v{SCHEMA_VERSION}. "
                               f"Re-index the documents into a new QDRANT_COLLECTION.")


def vector_store(client: QdrantClient, s: Settings, emb, sparse=None):
    """LangChain view of the chunk collection: hybrid (dense + BM25, fused by Qdrant with RRF) when a sparse
    model is given, otherwise dense only."""
    from langchain_qdrant import QdrantVectorStore, RetrievalMode
    mode = RetrievalMode.HYBRID if sparse is not None else RetrievalMode.DENSE
    return QdrantVectorStore(client=client, collection_name=s.chunks_collection, embedding=emb,
                             sparse_embedding=sparse, retrieval_mode=mode, vector_name=DENSE,
                             sparse_vector_name=SPARSE, validate_collection_config=False)


# ------------------------------------------------------------------ filters
def role_principals(roles=()) -> list[str]:
    return [f"role:{r}" for r in roles]


def visible_filter(owner: str, doc_ids: list[str] | None = None, roles=()) -> Filter:
    """RBAC filter. A visitor may search chunks they own, public chunks, and chunks shared with any of their
    roles (metadata.access holds "role:<name>" entries). Optionally narrowed to some documents."""
    should = [FieldCondition(key="metadata.owner", match=MatchAny(any=[owner, PUBLIC]))]
    if roles:
        should.append(FieldCondition(key="metadata.access", match=MatchAny(any=role_principals(roles))))
    must = [FieldCondition(key="metadata.doc_id", match=MatchAny(any=doc_ids))] if doc_ids else []
    return Filter(should=should, must=must)


def _doc_chunks(doc_id: str) -> Filter:
    return Filter(must=[FieldCondition(key="metadata.doc_id", match=MatchValue(value=doc_id))])


# --------------------------------------------------------------- registry
def register(client: QdrantClient, s: Settings, doc: dict) -> None:
    client.upsert(s.registry_collection, [PointStruct(id=point_id("doc:" + doc["doc_id"]), vector=[0.0],
                                                      payload={"kind": "doc", **doc})])


def list_documents(client: QdrantClient, s: Settings, owner: str, roles=()) -> list[dict]:
    """Documents the visitor may see: own, public, and shared with one of their roles."""
    should = [FieldCondition(key="owner", match=MatchAny(any=[owner, PUBLIC]))]
    if roles:
        should.append(FieldCondition(key="access", match=MatchAny(any=role_principals(roles))))
    flt = Filter(must=[FieldCondition(key="kind", match=MatchValue(value="doc"))], should=should)
    pts, _ = client.scroll(s.registry_collection, scroll_filter=flt, limit=200, with_payload=True)
    docs = [p.payload for p in pts]
    return sorted(docs, key=lambda d: (d["owner"] != PUBLIC, d.get("uploaded_at", 0)))


def uploads_last_24h(client: QdrantClient, s: Settings, owner: str) -> int:
    flt = Filter(must=[FieldCondition(key="kind", match=MatchValue(value="doc")),
                       FieldCondition(key="owner", match=MatchValue(value=owner)),
                       FieldCondition(key="uploaded_at", range=Range(gte=time.time() - 86400))])
    return client.count(s.registry_collection, count_filter=flt).count


def delete_document(client: QdrantClient, s: Settings, doc_id: str, owner: str) -> bool:
    """Only the uploader can delete their document; the public sample can't be deleted from the UI."""
    found = client.retrieve(s.registry_collection, [point_id("doc:" + doc_id)], with_payload=True)
    if not found or found[0].payload.get("owner") != owner or owner == PUBLIC:
        return False
    client.delete(s.chunks_collection, points_selector=_doc_chunks(doc_id))
    client.delete(s.registry_collection, points_selector=[point_id("doc:" + doc_id)])
    return True


def unregister(client: QdrantClient, s: Settings, doc_id: str) -> None:
    """Remove a document from the list (admin scripts only; the UI uses delete_document)."""
    client.delete(s.registry_collection, points_selector=[point_id("doc:" + doc_id)])


def delete_chunks(client: QdrantClient, s: Settings, doc_id: str) -> None:
    client.delete(s.chunks_collection, points_selector=_doc_chunks(doc_id))


# ------------------------------------------------------------------ chat history
# Each conversation is one registry point (kind "chat"), private to its owner. "uploaded_at" holds the time the
# chat started, so the same 24-hour cleanup that removes uploads removes chats too.
def save_chat(client: QdrantClient, s: Settings, owner: str, chat_id: str, messages: list[dict],
              created_at: float) -> None:
    first = next((m["content"] for m in messages if m["role"] == "user"), "New chat")
    title = first if len(first) <= 60 else first[:57].rstrip() + "…"
    client.upsert(s.registry_collection, [PointStruct(id=point_id("chat:" + chat_id), vector=[0.0], payload={
        "kind": "chat", "owner": owner, "chat_id": chat_id, "title": title, "messages": messages,
        "uploaded_at": created_at, "updated_at": time.time()})])


def _owner_chats(owner: str, cutoff: float) -> Filter:
    return Filter(must=[FieldCondition(key="kind", match=MatchValue(value="chat")),
                        FieldCondition(key="owner", match=MatchValue(value=owner)),
                        FieldCondition(key="uploaded_at", range=Range(gte=cutoff))])


def list_chats(client: QdrantClient, s: Settings, owner: str) -> list[dict]:
    """The owner's chats from the last ttl_hours, newest first (titles only, not the messages)."""
    pts, _ = client.scroll(s.registry_collection, scroll_filter=_owner_chats(owner, time.time() - s.ttl_hours * 3600),
                           limit=100, with_payload=["chat_id", "title", "uploaded_at", "updated_at"])
    return sorted((p.payload for p in pts), key=lambda c: c.get("updated_at", 0), reverse=True)


def load_chat(client: QdrantClient, s: Settings, owner: str, chat_id: str) -> dict | None:
    found = client.retrieve(s.registry_collection, [point_id("chat:" + chat_id)], with_payload=True)
    if not found or found[0].payload.get("owner") != owner or found[0].payload.get("kind") != "chat":
        return None                               # someone else's chat, or expired
    return found[0].payload


def delete_chat(client: QdrantClient, s: Settings, owner: str, chat_id: str) -> bool:
    if load_chat(client, s, owner, chat_id) is None:
        return False
    client.delete(s.registry_collection, points_selector=[point_id("chat:" + chat_id)])
    return True


def cleanup_expired(client: QdrantClient, s: Settings) -> int:
    """Delete visitor uploads and chats older than ttl_hours (never the public sample). Returns documents removed."""
    cutoff = time.time() - s.ttl_hours * 3600
    old_docs = Filter(must=[FieldCondition(key="kind", match=MatchValue(value="doc")),
                            FieldCondition(key="uploaded_at", range=Range(lt=cutoff))],
                      must_not=[FieldCondition(key="owner", match=MatchValue(value=PUBLIC))])
    n = client.count(s.registry_collection, count_filter=old_docs).count
    if n:
        client.delete(s.chunks_collection, points_selector=Filter(
            must=[FieldCondition(key="metadata.uploaded_at", range=Range(lt=cutoff))],
            must_not=[FieldCondition(key="metadata.owner", match=MatchValue(value=PUBLIC))]))
        client.delete(s.registry_collection, points_selector=old_docs)
    client.delete(s.registry_collection, points_selector=Filter(must=[
        FieldCondition(key="kind", match=MatchValue(value="chat")),
        FieldCondition(key="uploaded_at", range=Range(lt=cutoff))]))
    return n
