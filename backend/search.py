"""Lesson 4: compare BM25, dense and hybrid search side by side for one question.

Usage:  python search.py "What does A.8.5 require?" [-k 5]
"""
import sys

from retrievers import build_retrievers


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    k = int(sys.argv[sys.argv.index("-k") + 1]) if "-k" in sys.argv else 5
    query = sys.argv[1]
    bm25, dense, hybrid, client = build_retrievers(k=k)
    print(f"Q: {query}\n")
    for name, r in [("BM25", bm25), ("DENSE", dense), ("HYBRID (RRF)", hybrid)]:
        print(f"--- {name}")
        for i, d in enumerate(r.invoke(query), 1):
            m = d.metadata
            why = " ".join(f"{k}={m[k]}" for k in ("bm25_rank", "dense_rank", "rrf_score") if k in m)
            print(f"  {i}. {m['chunk_id']:<45} {why}")
        print()
    client.close()


if __name__ == "__main__":
    main()