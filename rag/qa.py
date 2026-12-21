"""Question answering: search the visitor's visible chunks (hybrid BM25 + dense), rerank them with a
cross-encoder, then answer with numbered citations. Mathematics is written in LaTeX so the chat can render it.
Every answer reports per-stage latency and token use; identical questions are served from a private cache."""
from __future__ import annotations

import re
import time

from langchain_core.prompts import ChatPromptTemplate

from .config import Settings
from .models import to_text
from .store import vector_store, visible_filter

NOT_FOUND = "I could not find this in the documents."
NO_ANSWER = ("The model used its whole answer budget on reasoning and returned no text. "
             "Please ask again, or ask a narrower question.")

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below.\n"
     "After each fact, cite its source number like [1] or [2].\n"
     "Write all mathematics in LaTeX: inline as $...$ and displayed equations as $$...$$ on their own lines. "
     "When a source gives an equation in $$...$$, copy that LaTeX exactly and keep its equation number.\n"
     "Sources marked [figure] are descriptions of figures; say so when you use them.\n"
     f"If the answer is not in the context, say exactly: {NOT_FOUND}"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def format_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        path = " > ".join(m.get("headings") or []) or "(no heading)"
        kind = f" [{m['kind']}]" if m.get("kind") in ("equation", "figure", "table") else ""
        parts.append(f"[{i}]{kind} {m.get('doc_name', '')} | {path} (page {m.get('pages')})\n{m.get('raw_text', '')}")
    return "\n\n".join(parts)


def normalise_math(text: str) -> str:
    r"""Streamlit renders $...$ and $$...$$; models sometimes use \( \) and \[ \] instead."""
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.S)
    return text


_CACHE: dict[tuple, tuple[float, dict]] = {}


def retrieve(client, s: Settings, emb, question: str, owner: str, doc_ids=None, sparse=None, reranker=None,
             roles=(), k: int | None = None) -> tuple[list, dict]:
    """Hybrid (or dense) search, then optional cross-encoder reranking. Returns (docs, timings in ms)."""
    k = k or s.top_k
    t0 = time.perf_counter()
    store = vector_store(client, s, emb, sparse)
    n = max(s.rerank_candidates, k) if reranker is not None else k
    docs = store.similarity_search(question, k=n, filter=visible_filter(owner, doc_ids, roles))
    t1 = time.perf_counter()
    if reranker is not None and docs:
        scores = list(reranker.rerank(question, [d.metadata.get("raw_text") or d.page_content for d in docs]))
        ranked = sorted(zip(scores, range(len(docs))), key=lambda x: -x[0])
        docs = [docs[i] for _, i in ranked]
    t2 = time.perf_counter()
    return docs[:k], {"retrieve_ms": round((t1 - t0) * 1000), "rerank_ms": round((t2 - t1) * 1000)}


def strip_stray_refusal(text: str) -> str:
    """Models sometimes append the refusal sentence after a full, cited answer. Keep the answer, drop it."""
    text = text.strip()
    body = text.replace(NOT_FOUND, "").strip()
    if body and NOT_FOUND in text and re.search(r"\[\d+\]", body) and len(body) > 40:
        return body
    return text


def answer(client, s: Settings, emb, llm, question: str, owner: str, doc_ids: list[str] | None = None,
           sparse=None, reranker=None, roles=(), fingerprint: str = "") -> dict:
    """fingerprint: anything that changes what the visitor can see (e.g. their document ids), so a cached
    answer is never reused after documents change. The cache is per visitor: answers are never shared."""
    key = (owner, tuple(sorted(roles)), tuple(doc_ids or ()), fingerprint, " ".join(question.lower().split()))
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < s.answer_cache_seconds:
        return {**hit[1], "metrics": {**hit[1]["metrics"], "cached": True}}
    t_start = time.perf_counter()
    docs, metrics = retrieve(client, s, emb, question, owner, doc_ids, sparse, reranker, roles)
    if not docs:
        return {"answer": NOT_FOUND, "sources": [], "metrics": {**metrics, "llm_ms": 0, "cached": False}}
    t_llm = time.perf_counter()
    msg = llm.invoke(PROMPT.format_prompt(context=format_context(docs), question=question))
    text = to_text(msg.content)
    usage = getattr(msg, "usage_metadata", None) or {}
    metrics.update(llm_ms=round((time.perf_counter() - t_llm) * 1000),
                   total_ms=round((time.perf_counter() - t_start) * 1000),
                   input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"), cached=False)
    sources = [{"n": i, "document": d.metadata.get("doc_name", ""), "kind": d.metadata.get("kind", "text"),
                "section": " > ".join(d.metadata.get("headings") or []) or "(no heading)",
                "pages": d.metadata.get("pages", []), "text": d.metadata.get("raw_text", "")}
               for i, d in enumerate(docs, 1)]
    result = {"answer": normalise_math(strip_stray_refusal(text)) or NO_ANSWER, "sources": sources,
              "metrics": metrics}
    if text.strip():                       # never cache an empty answer
        if len(_CACHE) > 500:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = (time.time(), result)
    return result
