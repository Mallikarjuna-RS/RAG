"""Lesson 8: the RAG as a web backend (FastAPI).

Run:   uvicorn api:app --reload
Try:   open http://127.0.0.1:8000/docs  (interactive page: click /ask -> Try it out)

Endpoints:
  GET  /health   -> is the server up, how many chunks are indexed
  POST /ask      -> {"question": "...", "doc_id": optional}  ->  {"answer": "...", "sources": [...]}
                    doc_id limits the search to one PDF (e.g. "iso27001"); leave it out to search all
"""
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel, Field
from answer import PROMPT, format_context
from indexing import COLLECTION, doc_filter, get_client, get_embeddings

load_dotenv()
rag: dict[str, Any] = {}   # filled once at startup, reused by every request


@asynccontextmanager
async def lifespan(app: FastAPI):
    emb, _ = get_embeddings()
    client = get_client()
    rag["client"] = client
    try:
        # Skip startup dummy-embedding probe so the API stays bootable if NVIDIA NIM is degraded.
        rag["store"] = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION,
            embedding=emb,
            validate_collection_config=False,
        )
        llm = ChatNVIDIA(
            model=os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
            temperature=0,
            max_completion_tokens=4096,
        )
        rag["chain"] = PROMPT | llm
        yield
    finally:
        client.close()
        rag.clear()


app = FastAPI(title="Document RAG", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["Who must conduct internal audits?"])
    doc_id: str | None = Field(default=None, max_length=100, examples=[None],
                               description="Search only this document (its file name without .pdf)")


def to_text(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": rag["client"].count(COLLECTION).count}


@app.post("/ask")
def ask(q: Question):
    try:
        flt = doc_filter([q.doc_id]) if q.doc_id else None
        docs = rag["store"].similarity_search(q.question, k=5, filter=flt)                            # 1. search
        answer = to_text(rag["chain"].invoke({"context": format_context(docs), "question": q.question}).content)  # 2. answer
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Upstream RAG service error: {exc}") from exc
    sources = [
        {
            "n": i,
            "document": d.metadata.get("doc_id", ""),
            "section": (d.metadata.get("headings") or ["(no heading)"])[-1],
            "pages": d.metadata.get("pages", []),
        }
        for i, d in enumerate(docs, 1)
    ]
    return {"question": q.question, "answer": answer, "sources": sources}