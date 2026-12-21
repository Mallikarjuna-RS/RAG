"""Embeddings (local Hugging Face model or NVIDIA), NVIDIA chat model, and offline stand-ins for tests (RAG_FAKE=1)."""
from __future__ import annotations

import hashlib
import re

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings, SparseVector

from .config import Settings


class FakeEmbeddings(Embeddings):
    """Hashed word/char features; offline tests only."""
    dim = 512

    def _v(self, s: str) -> list[float]:
        toks = re.findall(r"[a-z0-9.]+", s.lower())
        v = np.zeros(self.dim)
        for t in toks + [t[i:i + 4] for t in toks for i in range(max(1, len(t) - 3))]:
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1 if h & 1 else -1
        return (v / (np.linalg.norm(v) + 1e-9)).tolist()

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)


class FakeLLM:
    """Returns the first sentence of source [1] with a citation; offline tests only."""

    def invoke(self, messages):
        text = messages.to_string() if hasattr(messages, "to_string") else str(messages)
        text = text.split("Context:", 1)[-1]                     # skip the instructions
        m = re.search(r"\[1\][^\n]*\n([^\n.]+\.)", text)
        content = f"{m.group(1).strip()} [1]" if m else "I could not find this in the documents."
        return type("Msg", (), {"content": content})()


class LocalEmbeddings(Embeddings):
    """A Hugging Face embedding model run on CPU with ONNX (fastembed). Downloaded once, then cached.
    Queries and passages are embedded differently (bge adds its search instruction to queries)."""

    def __init__(self, model: str):
        import os
        from fastembed import TextEmbedding
        cache = os.path.join(os.path.expanduser("~"), ".cache", "fastembed")
        self.model = TextEmbedding(model_name=model, cache_dir=cache)

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.passage_embed(list(texts), batch_size=16)]

    def embed_query(self, text):
        return next(iter(self.model.query_embed(text))).tolist()


def get_embeddings(s: Settings):
    """Returns (embeddings, model name). The name is stored with the index so models are never mixed."""
    if s.fake:
        return FakeEmbeddings(), "fake-hash-512"
    if s.embed_provider == "local":
        return LocalEmbeddings(s.local_embed_model), f"local:{s.local_embed_model}"
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
    return NVIDIAEmbeddings(model=s.embed_model, api_key=s.nvidia_api_key, truncate="END"), s.embed_model


class FakeSparse(SparseEmbeddings):
    """Hashed term counts as a sparse vector; offline tests only (stands in for BM25)."""

    def _v(self, s: str):
        counts: dict[int, float] = {}
        for t in re.findall(r"[a-z0-9.]+", s.lower()):
            k = int(hashlib.md5(t.encode()).hexdigest(), 16) % 100_000
            counts[k] = counts.get(k, 0.0) + 1.0
        return SparseVector(indices=list(counts), values=list(counts.values()))

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)


def get_sparse(s: Settings):
    """BM25 sparse vectors for hybrid search (Qdrant/bm25 via fastembed), or None in dense-only mode."""
    if s.retrieval_mode != "hybrid":
        return None
    if s.fake:
        return FakeSparse()
    import os
    from langchain_qdrant import FastEmbedSparse
    return FastEmbedSparse(model_name=s.sparse_model, cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "fastembed"))


class FakeReranker:
    """Word-overlap scores; offline tests only (stands in for the cross-encoder)."""

    def rerank(self, query: str, documents):
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [len(q & set(re.findall(r"[a-z0-9]+", d.lower()))) / (1 + len(q)) for d in documents]


def get_reranker(s: Settings):
    """Cross-encoder that reads (question, chunk) pairs together; None when reranking is off."""
    if not s.rerank:
        return None
    if s.fake:
        return FakeReranker()
    import os
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name=s.rerank_model, cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "fastembed"))


def get_llm(s: Settings):
    if s.fake:
        return FakeLLM()
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    return ChatNVIDIA(model=s.chat_model, api_key=s.nvidia_api_key, temperature=0, max_completion_tokens=16384,
                      timeout=180)  # reasoning model: room to think AND answer; slow answers allowed


def to_text(content) -> str:
    """Reasoning models may return a list of blocks instead of a string."""
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
