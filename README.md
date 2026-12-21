# DocRAG · Chat with your PDFs

A retrieval-augmented generation (RAG) app: upload a PDF, ask questions, and get answers that cite the exact section and page they came from. Search uses an open Hugging Face embedding model that runs inside the app, the answers come from an NVIDIA-hosted LLM, and the vectors are stored in Qdrant.

**Live demo:** _add your Streamlit link here_

## What it does

- **Multimodal:** pages with equations or figures are read by an NVIDIA vision-language model. Equations become LaTeX (rendered as formatted maths in the chat) and figures get text descriptions, so both can be searched and cited. If the vision service is unavailable, the PDF is still indexed as text.
- **Hybrid search:** every chunk has a dense vector (BAAI bge-base) and a BM25 sparse vector; Qdrant fuses both rankings with Reciprocal Rank Fusion. Set `RETRIEVAL_MODE=dense` to compare.
- **Chat:** a New chat button; your uploads stay available in your browser after a reload (private cookie, never in the URL) until they are deleted after 24 hours.

- **Upload any text PDF.** Limits: 100 pages, 20 MB, 3 uploads per visitor per day.
- **Keeps the document's structure.** Headings become section paths (for example `3 Results > 3.1 Current Density`). A table stays in one piece, or is split by rows with its header repeated in each part.
- **Every answer cites its sources** `[1] [2]`. You can open each source to see its section, pages and text.
- **Says so when it can't answer.** If the documents don't contain the answer, it replies *"I could not find this in the documents."* instead of guessing.
- **Private uploads.** Each visitor sees only their own uploads plus a shared sample document. Uploads are deleted automatically after 24 hours.
- **Checks files before using any credits.** Scanned, password-protected, oversized and non-PDF files are turned away with a clear message.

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

## Evaluation (backend, 26-question gold set on a standards document, NVIDIA embeddings)

| Retrieval | Hit@1 |
|---|---|
| Dense (NVIDIA embeddings) | **96.2 %** |
| Hybrid (dense + BM25) | 80.8 % |
| BM25 | 76.9 % |

Answer quality: correct source found 25/26, correct citation 25/26, refused all 3 of 3 questions that could not be answered from the document.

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
