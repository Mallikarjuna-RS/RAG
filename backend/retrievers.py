"""Lesson 4: three retrievers as LangChain components.

  BM25Retriever    keyword search (exact terms: "A.8.5", "pdepe", "Statement of Applicability")
  DenseRetriever   embedding search in Qdrant (meaning: "who checks the ISMS?" -> management review)
  HybridRetriever  both, fused with Reciprocal Rank Fusion (RRF)

All return LangChain Documents whose metadata carries chunk_id, headings, raw_text and
the rank/score from each retriever, so you can see WHY a chunk was returned.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

# ------------------------------------------------------------------ tokenizer
STOPWORDS = set("""a an the of in on at to for from by with and or is are was were be been being what which who
whom whose how when where why does do did this that these those it its as into than then there their they
shall should must may can will would could about over under any all each such not no nor so if
""".split())
CLAUSE_ID = re.compile(r"[a-z]\.\d+(?:\.\d+)+|\d+(?:\.\d+)+")      # a.8.5 (control), 9.2.1 (clause)
WORD = re.compile(CLAUSE_ID.pattern + r"|[a-z0-9]+(?:['-][a-z0-9]+)*")


def stem(w: str) -> str:
    """Deliberately tiny stemmer: audits -> audit, policies -> policy."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Lower-case, keep IDs like 'a.8.5' as ONE token (a default tokenizer would split it into
    'a', '8', '5' and destroy exact-ID search), and also emit '8.5' so '8.5' finds 'A.8.5'."""
    out = []
    for t in WORD.findall(text.lower()):
        if CLAUSE_ID.fullmatch(t):
            out.append(t)
            if t[0].isalpha():
                out.append(t[2:])                                # a.8.5 -> also 8.5
        elif t not in STOPWORDS:
            out.append(stem(t))
    return out


def load_chunks(path: str = "chunks.jsonl") -> list[Document]:
    docs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            meta = {k: v for k, v in r.items() if k != "contextualized_text"}
            docs.append(Document(id=r["chunk_id"], page_content=r["contextualized_text"], metadata=meta))
    return docs


def _copy(d: Document, **extra) -> Document:
    return Document(id=d.id, page_content=d.page_content, metadata={**d.metadata, **extra})


# ---------------------------------------------------------------- retrievers
class BM25Retriever(BaseRetriever):
    docs: list[Document]
    k: int = 5
    k1: float = 1.5          # term-frequency saturation
    b: float = 0.75          # length normalisation (long chunks are penalised)
    index: Any = None

    def model_post_init(self, __context: Any) -> None:
        self.index = BM25Okapi([tokenize(d.page_content) or ["_"] for d in self.docs], k1=self.k1, b=self.b)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        scores = self.index.get_scores(tokenize(query))
        order = sorted(range(len(self.docs)), key=lambda i: -scores[i])[: self.k]
        return [_copy(self.docs[i], bm25_score=round(float(scores[i]), 3), bm25_rank=r + 1)
                for r, i in enumerate(order) if scores[i] > 0]


class DenseRetriever(BaseRetriever):
    store: Any               # a LangChain VectorStore (QdrantVectorStore)
    k: int = 5

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = self.store.similarity_search_with_score(query, k=self.k)
        return [Document(id=d.metadata["chunk_id"], page_content=d.page_content,
                         metadata={**d.metadata, "dense_score": round(float(s), 3), "dense_rank": r + 1})
                for r, (d, s) in enumerate(hits)]


class HybridRetriever(BaseRetriever):
    """Reciprocal Rank Fusion: score(d) = sum over retrievers of 1 / (rrf_k + rank).
    Uses ranks, not raw scores, so BM25 scores (0..30) and cosine scores (0..1) never need
    to be put on the same scale. rrf_k=60 is the standard value from the original paper."""
    bm25: BM25Retriever
    dense: DenseRetriever
    k: int = 5
    candidates: int = 30
    rrf_k: int = 60

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        lists = [self.bm25.model_copy(update={"k": self.candidates}).invoke(query),
                 self.dense.model_copy(update={"k": self.candidates}).invoke(query)]
        fused: dict[str, float] = {}
        merged: dict[str, dict] = {}
        for lst in lists:
            for rank, d in enumerate(lst, 1):
                cid = d.metadata["chunk_id"]
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
                merged.setdefault(cid, {"doc": d, "meta": {}})["meta"].update(
                    {k: v for k, v in d.metadata.items() if k.startswith(("bm25_", "dense_"))})
        top = sorted(fused, key=lambda c: -fused[c])[: self.k]
        return [_copy(merged[c]["doc"], **merged[c]["meta"], rrf_score=round(fused[c], 5)) for c in top]


# ------------------------------------------------------------------- factory
def build_retrievers(chunks_path: str = "chunks.jsonl", k: int = 5):
    """Returns (bm25, dense, hybrid, client). Close the client when done."""
    from qdrant_client import QdrantClient
    from langchain_qdrant import QdrantVectorStore
    from indexing import COLLECTION, QDRANT_PATH, get_embeddings

    docs = load_chunks(chunks_path)
    emb, _ = get_embeddings()
    client = QdrantClient(path=QDRANT_PATH)
    store = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=emb)
    n_index = client.count(COLLECTION).count
    if n_index != len(docs):
        print(f"WARNING: index has {n_index} vectors but {chunks_path} has {len(docs)} chunks. "
              f"Run indexing.py so BM25 and dense search see the same chunks.")
    bm25 = BM25Retriever(docs=docs, k=k)
    dense = DenseRetriever(store=store, k=k)
    return bm25, dense, HybridRetriever(bm25=bm25, dense=dense, k=k), client