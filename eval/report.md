# DocRAG evaluation (2026-12-21)

Embeddings: `BAAI/bge-base-en-v1.5` · BM25: `Qdrant/bm25` · reranker: `Xenova/ms-marco-MiniLM-L-12-v2` · LLM: `nvidia/nemotron-3.5-lightning-30b-a3b` · top-5

Gold sets: NIST Cybersecurity Framework 2.0 (16 questions, 3 unanswerable); PINN amperometric biosensor paper (Electrochimica Acta) (16 questions, 3 unanswerable)

## Retrieval

| Mode | Hit@1 | Hit@5 | MRR@5 | Search latency (mean / p95) |
|---|---|---|---|---|
| dense | 30.8% | 76.9% | 0.471 | 8 / 10 ms |
| hybrid | 46.2% | 92.3% | 0.663 | 12 / 13 ms |
| hybrid + rerank | 57.7% | 84.6% | 0.699 | 512 / 606 ms |

## Answers: error taxonomy (hybrid + rerank)

| Outcome | Count | Rate |
|---|---|---|
| correct | 18 | 56.2% |
| correct_refusal | 6 | 18.8% |
| chunking_miss | 0 | 0.0% |
| retrieval_miss | 4 | 12.5% |
| citation_error | 2 | 6.2% |
| incomplete | 1 | 3.1% |
| hallucination | 1 | 3.1% |

Hallucination rate on unanswerable questions: 0.0%

## Latency and cost

Answer time: median 30.5 s, p95 81.8 s
LLM tokens per answer: mean 3,919

## Failures

| Doc | Id | Outcome | Question |
|---|---|---|---|
| NIST Cybersecurity Frame | n1 | citation_error | What are the six CSF Functions? |
| NIST Cybersecurity Frame | n11 | hallucination | Which category covers continuous monitoring of assets for anomalies? |
| PINN amperometric biosen | p1 | citation_error | Which kinetic mechanisms does the unified model cover? |
| PINN amperometric biosen | p2 | retrieval_miss | What is the architecture of the forward PINN (layers, neurons, activation)? |
| PINN amperometric biosen | p4 | incomplete | What boundary conditions are imposed at the outer boundary? |
| PINN amperometric biosen | p5 | retrieval_miss | How is the loss function of the network built? |
| PINN amperometric biosen | p6 | retrieval_miss | Why is the product weight w_P needed in the loss? |
| PINN amperometric biosen | p9 | retrieval_miss | How is electrode fouling introduced into the model? |

## Schema drift

Evaluation index: 0 chunks without schema v2.
Live index: 146 of 215 chunks without schema v2 (indexed before versioning; re-index to fix).
