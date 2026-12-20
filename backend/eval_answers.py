"""Lesson 7: check every answer automatically.

Usage:  python eval_answers.py
For each question in gold_iso27001.json:
  found   = the right clause/control is among the 5 search results
  cited   = the answer cites [n] where n is that clause/control
Plus out-of-scope questions, which must be refused.
"""
import json
import os
import re

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from answer import PROMPT, format_context
from indexing import COLLECTION, QDRANT_PATH, get_embeddings

load_dotenv()
REFUSAL = "could not find this in the document"
OUT_OF_SCOPE = ["What is the capital of France?", "Who won the 2011 Cricket World Cup?",
                "How do I bake a chocolate cake?"]


def is_hit(chunk_id: str, expect: str) -> bool:
    tail = chunk_id.split(":", 1)[1]
    return tail == expect if expect.startswith("A.") else tail.startswith(expect + "-")


def main() -> None:
    with open("gold_iso27001.json", encoding="utf-8") as fh:
        gold = json.load(fh)
    emb, _ = get_embeddings()
    client = QdrantClient(path=QDRANT_PATH)
    try:
        store = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=emb)
        llm = ChatNVIDIA(
            model=os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
            temperature=0,
            max_completion_tokens=4096,
        )
        chain = PROMPT | llm

        def ask(q: str):
            docs = store.similarity_search(q, k=5)
            content = chain.invoke({"context": format_context(docs), "question": q}).content
            ans = content if isinstance(content, str) else " ".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in content
            )
            return docs, ans

        found = cited = 0
        print(f"{'found':>6} {'cited':>6}  question")
        for g in gold:
            docs, ans = ask(g["q"])
            pos = next((i for i, d in enumerate(docs, 1) if is_hit(d.metadata["chunk_id"], g["expect"])), None)
            cites = {int(n) for n in re.findall(r"\[(\d+)\]", ans)}
            f, c = pos is not None, pos in cites
            found, cited = found + f, cited + c
            print(f"{'yes' if f else 'NO':>6} {'yes' if c else 'NO':>6}  {g['q'][:60]}")

        refused = 0
        print("\nOut-of-scope (must refuse):")
        for q in OUT_OF_SCOPE:
            _, ans = ask(q)
            ok = REFUSAL in ans.lower()
            refused += ok
            print(f"  {'refused' if ok else 'ANSWERED!':>9}  {q}")
    finally:
        client.close()

    n = len(gold)
    print(f"\nRight clause found : {found}/{n} = {100 * found / n:.0f}%")
    print(f"Right clause cited : {cited}/{n} = {100 * cited / n:.0f}%")
    print(f"Correctly refused  : {refused}/{len(OUT_OF_SCOPE)}")


if __name__ == "__main__":
    main()