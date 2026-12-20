"""Question answering: search the visitor's visible chunks, then answer with numbered citations."""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_qdrant import QdrantVectorStore

from .config import Settings
from .models import to_text
from .store import visible_filter

NOT_FOUND = "I could not find this in the documents."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below.\n"
     "After each fact, cite its source number like [1] or [2].\n"
     f"If the answer is not in the context, say exactly: {NOT_FOUND}"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def format_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        path = " > ".join(m.get("headings") or []) or "(no heading)"
        parts.append(f"[{i}] {m.get('doc_name', '')} | {path} (page {m.get('pages')})\n{m.get('raw_text', '')}")
    return "\n\n".join(parts)


def answer(client, s: Settings, emb, llm, question: str, owner: str, doc_ids: list[str] | None = None) -> dict:
    store = QdrantVectorStore(client=client, collection_name=s.chunks_collection, embedding=emb,
                              validate_collection_config=False)
    docs = store.similarity_search(question, k=s.top_k, filter=visible_filter(owner, doc_ids))
    if not docs:
        return {"answer": NOT_FOUND, "sources": []}
    text = to_text(llm.invoke(PROMPT.format_prompt(context=format_context(docs), question=question)).content)
    sources = [{"n": i, "document": d.metadata.get("doc_name", ""),
                "section": " > ".join(d.metadata.get("headings") or []) or "(no heading)",
                "pages": d.metadata.get("pages", []), "text": d.metadata.get("raw_text", "")}
               for i, d in enumerate(docs, 1)]
    return {"answer": text.strip(), "sources": sources}
