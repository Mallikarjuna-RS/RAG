"""Question answering: search the visitor's visible chunks (hybrid BM25 + dense), then answer with numbered
citations. Mathematics is written in LaTeX so the chat can render it."""
from __future__ import annotations

import re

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


def answer(client, s: Settings, emb, llm, question: str, owner: str, doc_ids: list[str] | None = None,
           sparse=None) -> dict:
    store = vector_store(client, s, emb, sparse)
    docs = store.similarity_search(question, k=s.top_k, filter=visible_filter(owner, doc_ids))
    if not docs:
        return {"answer": NOT_FOUND, "sources": []}
    text = to_text(llm.invoke(PROMPT.format_prompt(context=format_context(docs), question=question)).content)
    sources = [{"n": i, "document": d.metadata.get("doc_name", ""), "kind": d.metadata.get("kind", "text"),
                "section": " > ".join(d.metadata.get("headings") or []) or "(no heading)",
                "pages": d.metadata.get("pages", []), "text": d.metadata.get("raw_text", "")}
               for i, d in enumerate(docs, 1)]
    return {"answer": normalise_math(text.strip()) or NO_ANSWER, "sources": sources}
