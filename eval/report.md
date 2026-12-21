# DocRAG evaluation (2026-12-21)

Embeddings: `BAAI/bge-base-en-v1.5` · BM25: `Qdrant/bm25` · reranker: `Xenova/ms-marco-MiniLM-L-12-v2` · LLM: `nvidia/nemotron-3.5-lightning-30b-a3b` · top-5

Gold sets: NIST Cybersecurity Framework 2.0 (16 questions, 3 unanswerable); PINN amperometric biosensor paper (Electrochimica Acta) (16 questions, 3 unanswerable)

## Retrieval

| Mode | Hit@1 | Hit@5 | MRR@5 | Search latency (mean / p95) |
|---|---|---|---|---|
| dense | 30.8% | 76.9% | 0.471 | 8 / 10 ms |
| hybrid | 46.2% | 92.3% | 0.663 | 12 / 17 ms |
| hybrid + rerank | 57.7% | 84.6% | 0.699 | 510 / 583 ms |

## Schema drift

Evaluation index: 0 chunks without schema v2.
Live index: 215 of 215 chunks without schema v2 (indexed before versioning; re-index to fix).
