"""DocRAG: chat with PDFs. Streamlit front end for the RAG pipeline in rag/.

Run locally:  streamlit run streamlit_app.py
Secrets (Streamlit Cloud > App settings > Secrets, or a local .env):
  NVIDIA_API_KEY, QDRANT_URL, QDRANT_API_KEY   (required in the cloud)
  EMBED_PROVIDER (local|nvidia), LOCAL_EMBED_MODEL, NVIDIA_EMBED_MODEL, NVIDIA_CHAT_MODEL, SAMPLE_QUESTIONS, GITHUB_URL   (optional)
"""
from __future__ import annotations

import logging
import time
import uuid

import streamlit as st

from rag import ingest, qa, store
from rag.config import PUBLIC, Settings, secret
from rag.models import get_embeddings, get_llm

st.set_page_config(page_title="DocRAG · Chat with your PDFs", page_icon="📄", layout="wide")
log = logging.getLogger("docrag")
S = Settings()

DEFAULT_QUESTIONS = ["Summarize the main topics of this document.",
                     "What are the key requirements or recommendations?",
                     "Which tables does the document contain, and what do they show?"]


# ------------------------------------------------------------------ setup
@st.cache_resource(show_spinner="Loading the search model and connecting (the first start takes about a minute)…")
def resources():
    if not S.fake and not S.nvidia_api_key:
        from rag import config
        seen = ", ".join(config.secret_names()) or "none"
        why = f" Reading secrets failed with {config.SECRETS_ERROR}." if config.SECRETS_ERROR else ""
        raise RuntimeError(f"NVIDIA_API_KEY is missing. Add it to the app's secrets. "
                           f"Secret names the app can see: {seen}.{why}")
    emb, model_name = get_embeddings(S)
    client = store.get_client(S)
    store.ensure_collections(client, S, model_name, len(emb.embed_query("dimension probe")))
    return client, emb, get_llm(S)


@st.cache_data(ttl=3600, show_spinner=False)
def hourly_cleanup() -> int:
    """Runs at most once an hour per server: deletes visitor uploads older than the time limit."""
    client, _, _ = resources()
    return store.cleanup_expired(client, S)


try:
    client, emb, llm = resources()
    hourly_cleanup()
except Exception as e:  # noqa: BLE001
    log.exception("startup failed")
    st.error(f"The app could not start: {e}")
    st.stop()

ss = st.session_state
ss.setdefault("sid", uuid.uuid4().hex)          # this browser tab's private id (not put in the URL: links stay safe to share)
ss.setdefault("messages", [])
ss.setdefault("processed", set())
ss.setdefault("q_times", [])
ss.setdefault("scope", "all")
ss.setdefault("upload_error", None)


# ---------------------------------------------------------------- sidebar
def upload_section() -> None:
    st.subheader("Add a PDF")
    f = st.file_uploader("Upload", type=["pdf"], label_visibility="collapsed",
                         help=f"Text-based PDFs (not scans), up to {S.max_pages} pages and {S.max_mb} MB.")
    st.caption(f"Up to {S.max_pages} pages · {S.max_mb} MB · {S.max_uploads_per_day} uploads a day")
    if ss.upload_error:                            # stays visible until the next upload
        name, reason = ss.upload_error
        st.error(f"**{name}** was not indexed. {reason}")
    if not f or f.file_id in ss.processed:
        return
    ss.processed.add(f.file_id)                   # never process the same file twice on reruns
    ss.upload_error = None
    with st.status(f"Indexing **{f.name}**", expanded=True) as status:
        bar = st.progress(0.0, text="Starting…")
        try:
            info = ingest.ingest_pdf(client, S, emb, f.getvalue(), f.name, ss.sid,
                                     progress=lambda stage, frac: bar.progress(frac, text=stage))
        except ingest.UploadError as e:
            ss.upload_error = (f.name, str(e))
            info = None
        except Exception:  # noqa: BLE001
            log.exception("upload failed")
            ss.upload_error = (f.name, "Something went wrong while indexing. Please try again in a minute.")
            info = None
        if info is None:
            status.update(label=f"Not indexed: {f.name}", state="error", expanded=False)
        else:
            status.update(label=f"Ready: {info['name']}", state="complete", expanded=False)
    if info is None:
        st.rerun()                                  # the reason is shown below the uploader (see upload_section)
    ss.scope = info["doc_id"]
    st.toast(f"{info['name']}: {info['pages']} pages, {info['chunks']} sections indexed in {info['seconds']} s", icon="✅")
    st.rerun()


def documents_section(docs: list[dict]) -> None:
    st.subheader("Documents")
    if not docs:
        st.caption("No documents yet. Upload a PDF to start.")
        return
    for d in docs:
        mine = d["owner"] != PUBLIC
        left, right = st.columns([5, 1], vertical_alignment="center")
        tag = "Your upload" if mine else "Sample"
        left.markdown(f"{'📄' if mine else '📘'} **{d['name']}**  \n"
                      f"<small>{tag} · {d['pages']} pages · {d['chunks']} sections</small>", unsafe_allow_html=True)
        if mine and right.button("", icon=":material/delete:", key=f"del-{d['doc_id']}",
                                 help="Delete this document"):
            store.delete_document(client, S, d["doc_id"], ss.sid)
            if ss.scope == d["doc_id"]:
                ss.scope = "all"
            st.rerun()


def scope_section(docs: list[dict]) -> list[str] | None:
    options = {"all": "All documents", **{d["doc_id"]: d["name"] for d in docs}}
    if ss.scope not in options:
        ss.scope = "all"
    st.selectbox("Search in", list(options), format_func=options.get, key="scope")
    return None if ss.scope == "all" else [ss.scope]


with st.sidebar:
    st.title("📄 DocRAG")
    st.caption("Ask questions about PDFs. Every answer cites the section and page it came from.")
    upload_section()
    st.divider()
    docs = store.list_documents(client, S, ss.sid)
    documents_section(docs)
    scope = scope_section(docs) if docs else None
    st.divider()
    with st.expander("How it works"):
        st.markdown(
            "1. **Parse**: the PDF is read with its headings, sub-sections and tables.\n"
            "2. **Chunk**: text is split by section; each piece keeps its heading path; tables stay whole.\n"
            "3. **Embed**: an open embedding model (BAAI bge-base) turns each piece into a vector, stored in Qdrant.\n"
            "4. **Retrieve**: your question finds the 5 most relevant pieces.\n"
            "5. **Answer**: an NVIDIA LLM answers **only** from those pieces, citing them as [1], [2]...")
    st.caption(f"🔒 Your uploads are visible only to you and are deleted after {S.ttl_hours} hours. "
               "Refreshing the page starts a new session.")
    st.caption(f"[Source code on GitHub]({secret('GITHUB_URL') or 'https://github.com/Mallikarjuna-RS/RAG'})")
    if ss.messages and st.button("Clear chat"):
        ss.messages = []
        st.rerun()


# ------------------------------------------------------------------- chat
def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s_ in sources:
            pages = ", ".join(map(str, s_["pages"])) or "?"
            st.markdown(f"**[{s_['n']}] {s_['document']}** · {s_['section']} · page {pages}")
            snippet = s_["text"][:400] + ("…" if len(s_["text"]) > 400 else "")
            st.caption(snippet)


def ask(question: str) -> None:
    now = time.time()
    ss.q_times = [t for t in ss.q_times if now - t < 3600]
    ss.messages.append({"role": "user", "content": question})
    if len(ss.q_times) >= S.max_questions_per_hour:
        ss.messages.append({"role": "assistant", "content": "You've reached the question limit for this hour. "
                                                            "Please try again later.", "sources": []})
        return
    ss.q_times.append(now)
    try:
        t0 = time.time()
        r = qa.answer(client, S, emb, llm, question, ss.sid, scope)
        r["seconds"] = round(time.time() - t0, 1)
    except Exception:  # noqa: BLE001
        log.exception("answer failed")
        r = {"answer": "The language model is unavailable right now. Please try again in a minute.", "sources": []}
    ss.messages.append({"role": "assistant", "content": r["answer"], "sources": r["sources"],
                        "seconds": r.get("seconds")})


st.title("Chat with your PDFs")
st.caption("Answers come **only** from the documents, with numbered citations to the section and page.")

if not ss.messages:
    if docs:
        st.markdown("##### Try a question")
        questions = [q.strip() for q in (secret("SAMPLE_QUESTIONS") or "").split("|") if q.strip()] or DEFAULT_QUESTIONS
        cols = st.columns(len(questions))
        for col, q in zip(cols, questions):
            if col.button(q, key=f"starter-{q}", width="stretch"):
                with st.spinner("Searching the documents…"):
                    ask(q)
                st.rerun()
    else:
        st.info("Upload a PDF in the sidebar to start.")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_sources(m.get("sources", []))
            if m.get("seconds") is not None:
                st.caption(f"Answered in {m['seconds']} s")

if prompt := st.chat_input("Ask a question about your documents", disabled=not docs):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("Searching the documents…"):
        ask(prompt)
    st.rerun()
