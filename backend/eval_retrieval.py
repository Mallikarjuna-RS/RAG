"""Lesson 4: measure BM25 vs dense vs hybrid on an answer key.

Usage:  python eval_retrieval.py [gold_iso27001.json] [--show-misses]

A hit = the expected clause/control appears in the results:
  "A.8.13" -> chunk_id  <doc>:A.8.13
  "9.2.1"  -> any chunk of section 9.2.1 (chunk_id <doc>:9.2.1-<title>:<n>)
Metrics: Hit@1 (top result right), Hit@5 (right answer anywhere in top 5),
         MRR (mean of 1/rank of the first right answer: rewards ranking it high).
"""
import json
import statistics
import sys
from collections import defaultdict

from retrievers import build_retrievers


def is_hit(chunk_id: str, expect: str) -> bool:
    tail = chunk_id.split(":", 1)[1]
    return tail == expect if expect.startswith("A.") else tail.startswith(expect + "-")


def first_rank(docs, expect) -> int | None:
    return next((i for i, d in enumerate(docs, 1) if is_hit(d.metadata["chunk_id"], expect)), None)


def main() -> None:
    gold_path = next((a for a in sys.argv[1:] if not a.startswith("--")), "gold_iso27001.json")
    gold = json.load(open(gold_path))
    bm25, dense, hybrid, client = build_retrievers(k=5)
    modes = {"bm25": bm25, "dense": dense, "hybrid": hybrid}
    ranks = {m: [] for m in modes}
    for g in gold:
        for m, r in modes.items():
            ranks[m].append(first_rank(r.invoke(g["q"]), g["expect"]))
    client.close()

    def metrics(rs):
        return (100 * statistics.mean(r == 1 for r in rs), 100 * statistics.mean(r is not None for r in rs),
                100 * statistics.mean(1 / r if r else 0 for r in rs))

    print(f"{len(gold)} questions\n")
    print(f"{'mode':<8} {'Hit@1':>7} {'Hit@5':>7} {'MRR':>7}")
    for m in modes:
        print(f"{m:<8} " + " ".join(f"{x:7.1f}" for x in metrics(ranks[m])))

    by_type = defaultdict(list)
    for i, g in enumerate(gold):
        by_type[g["type"]].append(i)
    print(f"\nHit@1 by question type     " + "  ".join(f"{m:>7}" for m in modes))
    for t, idx in by_type.items():
        print(f"  {t:<16} (n={len(idx):>2})   " + "  ".join(
            f"{100 * statistics.mean(ranks[m][i] == 1 for i in idx):7.1f}" for m in modes))

    if "--show-misses" in sys.argv:
        print("\nPer question: rank of the right answer (- = not in top 5)")
        for i, g in enumerate(gold):
            cells = "  ".join(f"{(ranks[m][i] or '-')!s:>6}" for m in modes)
            print(f"  {cells}   {g['expect']:<7} {g['q'][:60]}")


if __name__ == "__main__":
    main()