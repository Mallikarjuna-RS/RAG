"""Lesson 6: search + answer.

Usage:  python answer.py "Who must conduct internal audits?"
        python answer.py            (ask questions in a loop; type 'exit' to stop)
"""
import os
import sys

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_qdrant import QdrantVectorStore
from indexing import COLLECTION, get_client, get_embeddings

load_dotenv()

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below.\n"
     "After each fact, cite its source number like [1] or [2].\n"
     "If the answer is not in the context, say: I could not find this in the document."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def format_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        parts.append(f"[{i}] {m.get('doc_id', '')} | {' > '.join(m['headings'])} (page {m['pages']})\n{m['raw_text']}")
    return "\n\n".join(parts)


def main() -> None:
    emb, _ = get_embeddings()
    client = get_client()
    try:
        store = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=emb)
        llm = ChatNVIDIA(
            model=os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
            temperature=0,
            max_completion_tokens=4096,
        )
        chain = PROMPT | llm

        questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else iter(lambda: input("\nQuestion: "), "exit")
        for q in questions:
            if not q.strip():
                continue
            docs = store.similarity_search(q, k=5)                                   # 1. search
            answer = chain.invoke({"context": format_context(docs), "question": q})   # 2. answer
            print(f"\n{answer.content}")
            print("\nSources:")
            for i, d in enumerate(docs, 1):
                heading = (d.metadata.get("headings") or ["(no heading)"])[-1]
                print(f"  [{i}] {d.metadata.get('doc_id', '')} | {heading}  (page {d.metadata['pages']})")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        client.close()


if __name__ == "__main__":
    main()