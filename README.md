# DocRAG · Chat with your PDFs

A retrieval-augmented generation (RAG) app: upload a PDF, ask questions, and get answers that cite the exact section and page they came from. Search uses an open Hugging Face embedding model that runs inside the app, the answers come from an NVIDIA-hosted LLM, and the vectors are stored in Qdrant.

**Live demo:** _add your Streamlit link here_

## What it does

- **Multimodal:** pages with equations or figures are read by an NVIDIA vision-language model. Equations become LaTeX (rendered as formatted maths in the chat) and figures get text descriptions, so both can be searched and cited. If the vision service is unavailable, the PDF is still indexed as text.
- **Hybrid search + reranking:** every chunk has a dense vector (BAAI bge-base) and a BM25 sparse vector; Qdrant fuses both rankings with Reciprocal Rank Fusion into 20 candidates, and a cross-encoder (`ms-marco-MiniLM-L-12-v2`) re-scores them to keep the best 5.
- **RBAC metadata filtering:** every chunk carries its owner and access roles. A visitor sees their own documents, public ones, and documents shared with a team role they unlocked with a team code (`TEAM_CODES`). The filter is applied inside the vector search, so restricted chunks are never retrieved.
- **Citation grounding:** answers use only retrieved chunks, cite them as [1], [2], and refuse when the answer is not there.
- **Evaluation with a failure taxonomy:** `scripts/evaluate.py` measures Hit@1/Hit@5/MRR for dense, hybrid and hybrid + rerank, and labels every answer as correct, chunking miss, retrieval miss, false refusal, citation error, incomplete or hallucination. Results: [`eval/report.md`](eval/report.md).
- **Latency and cost control:** per-answer timings (search, rerank, LLM) and token counts; a private 1-hour answer cache; local embeddings and reranker (no per-call cost); upload and question limits.
- **Schema versioning:** the stored data layout is versioned; the app refuses an index written in a layout it does not understand (schema drift) instead of returning wrong results.
- **Chat:** New chat, Recent chats, and uploads that survive a reload, all private to the browser and deleted after 24 hours.
- **Engineering:** 23 offline tests run on every push (GitHub Actions); pinned dependencies; keys only in secrets.

## Architecture

```
PDF ──► check (pages/size/password/scanned) ──► parse (PyMuPDF4LLM: headings, tables)
    ──► section-aware chunks (breadcrumbs, atomic tables) ──► BAAI/bge-base-en-v1.5 embeddings (local, ONNX on CPU)
    ──► Qdrant (payload: owner, doc_id, section, pages)

Question ──► embed ──► Qdrant search filtered to (visitor's docs + public sample) ──► top-5 chunks
         ──► NVIDIA chat model (nemotron-3.5-lightning) with a cite-or-refuse prompt ──► answer + sources
```

| Folder | Purpose |
|---|---|
| `streamlit_app.py` | The web UI: upload, document list, scope picker, chat with sources |
| `rag/` | Code the app uses: parser, chunker, store (Qdrant), ingest, qa, models, config |
| `backend/` | The original pipeline: Docling parsing, incremental indexing, a FastAPI `/ask` service, Docker files and the evaluation scripts |
| `scripts/` | `index_sample.py` (loads the shared sample) and `keepalive.py` |
| `tests/` | Offline tests: privacy, limits, deletion, cleanup and the UI |

## Why a local embedding model

Embeddings run inside the app with [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) (MIT, 768 dims, 0.21 GB, ONNX via fastembed). That makes search free, removes rate limits, and keeps the app working when a hosted embedding endpoint is down. Only the answer step calls NVIDIA. To use another model, set `LOCAL_EMBED_MODEL`; to use NVIDIA embeddings instead, set `EMBED_PROVIDER=nvidia` (`scripts/check_models.py` shows which NVIDIA models are up). Choose before indexing, because the index records the model that built it.

## Evaluation

Measured with `scripts/evaluate.py` on 26 answerable gold questions (NIST CSF 2.0 and a 13-page research paper with equations and tables), each with a verified evidence phrase; a hit means a retrieved chunk contains that phrase. Full report: [`eval/report.md`](eval/report.md).

| Retrieval mode | Hit@1 | Hit@5 | MRR@5 | Search latency |
|---|---|---|---|---|
| Dense (bge-base) | 30.8% | 76.9% | 0.471 | 8 ms |
| Hybrid (BM25 + dense, RRF) | 46.2% | **92.3%** | 0.663 | 12 ms |
| Hybrid + cross-encoder rerank | **57.7%** | 84.6% | **0.699** | 510 ms |

- BM25 lifts Hit@5 from 77% to 92%: many questions name exact identifiers (GV.OC, PR.AA, Adam) that keyword search matches precisely.
- Reranking puts the best chunk first more often (Hit@1 +11.5 points) but drops some correct chunks out of the top 5 and adds ~0.5 s: a measured trade-off, configurable with `RERANK`.
- No chunking misses: every evidence phrase is intact in a single chunk.

**Answers: error taxonomy** (32 questions incl. 6 unanswerable; hybrid + rerank; NVIDIA nemotron-3.5-lightning):

| Outcome | Rate | Notes |
|---|---|---|
| Correct answer or correct refusal | **75.0%** (24/32) | 18 correct + 6 correct refusals |
| Retrieval miss | 12.5% (4) | all on the research paper's method section (loss function, architecture, fouling) |
| Citation error | 6.2% (2) | automatic check; on review one answer (six CSF Functions) is correct but cites a differently worded chunk |
| Incomplete | 3.1% (1) | |
| Hallucination | 3.1% (1) → **0% after review** | the flagged number came from a file name the model quoted; the checker now ignores file names |
| Chunking miss | **0%** | |
| Hallucination on unanswerable questions | **0%** (0/6) | |

Latency: median 30.5 s, p95 81.8 s per answer (almost all LLM reasoning time; search + rerank ≈ 0.5 s); ~3,900 LLM tokens per answer. Next step from these results: the retrieval misses on dense methodology text suggest trying a larger rerank candidate pool or section-level query expansion.

The original backend (Docling + NVIDIA embeddings, ISO 27001, 26 questions) reached 96.2% Hit@1 with dense retrieval; see `backend/`.

## Large-file behaviour (100-page PDF, 2 CPU)

| Step | Result |
|---|---|
| Parse + chunk | 26 s → 477 chunks (163 tables) |
| Embedding | 15 batches of 32 |
| Peak memory | ~550–600 MB |
| End to end | about 1 minute |

Files over 100 pages are refused before parsing, so a large upload cannot crash the free hosting.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add NVIDIA_API_KEY (+ QDRANT_URL / QDRANT_API_KEY, or leave them empty to use a local folder)
# the first run downloads the embedding model (~0.2 GB) once
python scripts/index_sample.py path/to/sample.pdf "Sample name"   # optional shared sample
streamlit run streamlit_app.py
```

Offline tests (no API keys needed): `pip install pytest && pytest -q`

The full Docling pipeline and the API are in `backend/`: `pip install -r backend/requirements.txt`, then `python pdfreader.py file.pdf`, `python indexing.py`, `uvicorn api:app`, or `docker compose up`.

## Deploy (free)

1. **Qdrant Cloud:** create a free cluster and copy its URL and API key.
2. **Sample document:** with those values in `.env`, run `scripts/index_sample.py` once.
3. **Streamlit Community Cloud:** create a new app from this repo with main file `streamlit_app.py` and Python 3.13. Under *Secrets*, add:
   ```toml
   NVIDIA_API_KEY = "nvapi-..."
   QDRANT_URL = "https://....cloud.qdrant.io"
   QDRANT_API_KEY = "..."
   ```
4. **Keep-alive:** add `QDRANT_URL` and `QDRANT_API_KEY` as GitHub Actions secrets. The `keep-alive` workflow then pings the cluster every 3 days, because free clusters are paused after a week without use.

## Tech stack

Streamlit · LangChain (`langchain-nvidia-ai-endpoints`, `langchain-qdrant`) · Hugging Face BGE embeddings (fastembed / ONNX) · Qdrant · NVIDIA NIM · PyMuPDF4LLM · Docling · FastAPI · Docker

## License note

PyMuPDF / PyMuPDF4LLM are AGPL-3.0. This project is open source, which meets that licence's terms for a public demo.
