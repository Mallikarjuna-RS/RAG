"""Settings: read from Streamlit secrets (on Streamlit Cloud) or environment / .env (locally)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


SECRETS_ERROR: str | None = None     # why Streamlit secrets could not be read, if they could not


def secret(name: str, default: str | None = None) -> str | None:
    global SECRETS_ERROR
    try:
        import streamlit as st
        value = st.secrets.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    except Exception as e:  # noqa: BLE001 - no secrets file locally, or not running under Streamlit
        SECRETS_ERROR = f"{type(e).__name__}: {e}"[:200]
    value = os.getenv(name, default)
    return value.strip() if isinstance(value, str) else value


def secret_names() -> list[str]:
    """Names (never values) of the secrets the app can see, for the start-up error message."""
    try:
        import streamlit as st
        return sorted(str(k) for k in st.secrets.keys())
    except Exception:  # noqa: BLE001
        return []


def _int(name: str, default: int) -> int:
    return int(secret(name, str(default)))


@dataclass(frozen=True)
class Settings:
    nvidia_api_key: str | None = field(default_factory=lambda: secret("NVIDIA_API_KEY"))
    # "local" = a Hugging Face model running inside the app (free, no API calls); "nvidia" = NVIDIA hosted embeddings
    embed_provider: str = field(default_factory=lambda: secret("EMBED_PROVIDER", "local").lower())
    local_embed_model: str = field(default_factory=lambda: secret("LOCAL_EMBED_MODEL", "BAAI/bge-base-en-v1.5"))
    embed_model: str = field(default_factory=lambda: secret("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b"))
    chat_model: str = field(default_factory=lambda: secret("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"))
    qdrant_url: str | None = field(default_factory=lambda: secret("QDRANT_URL"))
    qdrant_api_key: str | None = field(default_factory=lambda: secret("QDRANT_API_KEY"))
    qdrant_path: str = field(default_factory=lambda: secret("QDRANT_PATH", "qdrant_local"))
    # v2 collections hold a dense vector AND a BM25 sparse vector per chunk (hybrid search)
    chunks_collection: str = field(default_factory=lambda: secret("QDRANT_COLLECTION", "docrag_chunks_v2"))
    registry_collection: str = field(default_factory=lambda: secret("QDRANT_REGISTRY", "docrag_documents_v2"))
    # "hybrid" = BM25 keyword search + dense search fused with RRF in Qdrant; "dense" = embeddings only
    retrieval_mode: str = field(default_factory=lambda: secret("RETRIEVAL_MODE", "hybrid").lower())
    sparse_model: str = field(default_factory=lambda: secret("SPARSE_MODEL", "Qdrant/bm25"))
    # multimodal: a vision model reads pages with equations/figures -> LaTeX equations + figure descriptions
    vision: bool = field(default_factory=lambda: secret("VISION", "1") == "1")
    vision_models: tuple = field(default_factory=lambda: tuple(m.strip() for m in secret(
        "VISION_MODELS", "nvidia/nemotron-3.5-super-vl-120b-a12b,qwen/qwen4-35b-a3b,nvidia/nemotron-3-nano-omni-30b-a3b-reasoning").split(",")
        if m.strip()))
    max_vision_pages: int = field(default_factory=lambda: _int("MAX_VISION_PAGES", 20))
    # reranking: hybrid search returns rerank_candidates chunks, a cross-encoder re-scores them, top_k are kept
    rerank: bool = field(default_factory=lambda: secret("RERANK", "1") == "1")
    rerank_model: str = field(default_factory=lambda: secret("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2"))
    rerank_candidates: int = field(default_factory=lambda: _int("RERANK_CANDIDATES", 20))
    # RBAC: "role:code" pairs. A visitor who enters a code gets that role and sees documents shared with it.
    team_codes: dict = field(default_factory=lambda: dict(
        reversed(pair.split(":", 1)) for pair in (secret("TEAM_CODES", "") or "").split(",") if ":" in pair))
    answer_cache_seconds: int = field(default_factory=lambda: _int("ANSWER_CACHE_SECONDS", 3600))
    # limits for public uploads (every page and question spends NVIDIA credits)
    max_pages: int = field(default_factory=lambda: _int("MAX_PAGES", 100))
    max_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 20))
    max_uploads_per_day: int = field(default_factory=lambda: _int("MAX_UPLOADS_PER_DAY", 3))
    max_questions_per_hour: int = field(default_factory=lambda: _int("MAX_QUESTIONS_PER_HOUR", 30))
    ttl_hours: int = field(default_factory=lambda: _int("UPLOAD_TTL_HOURS", 24))
    top_k: int = field(default_factory=lambda: _int("TOP_K", 5))
    fake: bool = field(default_factory=lambda: secret("RAG_FAKE", "0") == "1")   # offline tests only


PUBLIC = "public"            # owner of the preloaded sample documents, visible to every visitor
SCHEMA_VERSION = 2          # layout of stored chunks/registry; bump when it changes (see store.ensure_collections)
