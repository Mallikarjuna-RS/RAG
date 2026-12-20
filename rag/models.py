"""NVIDIA embeddings + chat model, and offline stand-ins for tests (RAG_FAKE=1)."""
from __future__ import annotations

import hashlib
import re

import numpy as np
from langchain_core.embeddings import Embeddings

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


def get_embeddings(s: Settings):
    if s.fake:
        return FakeEmbeddings(), "fake-hash-512"
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
    return NVIDIAEmbeddings(model=s.embed_model, api_key=s.nvidia_api_key, truncate="END"), s.embed_model


def get_llm(s: Settings):
    if s.fake:
        return FakeLLM()
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    return ChatNVIDIA(model=s.chat_model, api_key=s.nvidia_api_key, temperature=0, max_completion_tokens=4096)


def to_text(content) -> str:
    """Reasoning models may return a list of blocks instead of a string."""
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
