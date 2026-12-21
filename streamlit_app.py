"""DocRAG: chat with PDFs. Streamlit front end for the RAG pipeline in rag/.

Run locally:  streamlit run streamlit_app.py
Secrets (Streamlit Cloud > App settings > Secrets, or a local .env):
  NVIDIA_API_KEY, QDRANT_URL, QDRANT_API_KEY   (required in the cloud)
  EMBED_PROVIDER (local|nvidia), LOCAL_EMBED_MODEL, NVIDIA_EMBED_MODEL, NVIDIA_CHAT_MODEL,
  RETRIEVAL_MODE (hybrid|dense), VISION (1|0), VISION_MODELS, SAMPLE_QUESTIONS, GITHUB_URL   (optional)
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid

import streamlit as st

from rag import ingest, qa, store, vision
from rag.config import PUBLIC, Settings, secret
from rag.models import get_embeddings, get_llm, get_reranker, get_sparse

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
    return client, emb, get_llm(S), get_sparse(S), get_reranker(S)


@st.cache_data(ttl=3600, show_spinner=False)
def hourly_cleanup() -> int:
    """Runs at most once an hour per server: deletes visitor uploads older than the time limit."""
    client, *_ = resources()
    return store.cleanup_expired(client, S)


try:
    client, emb, llm, sparse, reranker = resources()
    hourly_cleanup()
except Exception as e:  # noqa: BLE001
    log.exception("startup failed")
    st.error(f"The app could not start: {e}")
    st.stop()

ss = st.session_state

# ------------------------------------------------------- visitor identity
# A random id kept in this browser's localStorage, so uploads and chats come back after a reload (until they
# expire). A tiny script on the page writes it into a hidden text box, which is how it reaches the app (cookies
# are not forwarded by every host, e.g. Streamlit Community Cloud). It is never put in the URL.
BRIDGE = "visitor_bridge"
BRIDGE_JS = """<style>.st-key-visitor_bridge{display:none}</style><script>(() => {
  const K = 'docrag_visitor';
  let v;
  try {
    v = localStorage.getItem(K);
    if (!/^[0-9a-f]{32}$/.test(v || '')) {
      v = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
      localStorage.setItem(K, v);
    }
  } catch (e) { return; }
  let tries = 0;
  const send = () => {
    const el = document.querySelector('.st-key-visitor_bridge input');
    if (!el) { if (++tries < 50) setTimeout(send, 200); return; }
    if (el.value === v) return;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true }));
  };
  send();
})();</script>"""


def visitor_id() -> str:
    raw = ss.get(BRIDGE, "")
    if isinstance(raw, str) and re.fullmatch(r"[0-9a-f]{32}", raw):
        return "v-" + hashlib.sha256(raw.encode()).hexdigest()[:24]
    return ss.setdefault("temp_sid", "t-" + uuid.uuid4().hex)   # until the browser has sent its id


ss.sid = visitor_id()
ss.setdefault("messages", [])
ss.setdefault("processed", set())
ss.setdefault("q_times", [])
ss.setdefault("scope", "all")
ss.setdefault("upload_error", None)
ss.setdefault("roles", [])                         # RBAC roles unlocked with a team code
ss.setdefault("usage", {"questions": 0, "cached": 0, "total_ms": 0, "tokens": 0})


# ---------------------------------------------------------------- sidebar
def upload_section() -> None:
    st.subheader("Add a PDF")
    f = st.file_uploader("Upload", type=["pdf"], label_visibility="collapsed",
                         help=f"Text-based PDFs (not scans), up to {S.max_pages} pages and {S.max_mb} MB.")
    st.caption(f"Up to {S.max_pages} pages · {S.max_mb} MB · {S.max_uploads_per_day} uploads a day")
    if ss.upload_error:                            # stays visible until the next upload
        name, reason = ss.upload_error
        st.error(f"**{name}** was not indexed. {reason}")
    share = []
    if ss.roles:
        choice = st.selectbox("Who can see the next upload", ["Only me"] + [f"Team: {r}" for r in ss.roles],
                              key="share-choice")
        share = [] if choice == "Only me" else [choice.removeprefix("Team: ")]
    if not f or f.file_id in ss.processed:
        return
    ss.processed.add(f.file_id)                   # never process the same file twice on reruns
    ss.upload_error = None
    with st.status(f"Indexing **{f.name}**", expanded=True) as status:
        bar = st.progress(0.0, text="Starting…")
        try:
            reader = None
            if S.vision and not S.fake:
                def reader(path, doc_id, page_sections, progress):
                    return vision.describe_pdf(path, doc_id, page_sections, S, progress=progress)
            info = ingest.ingest_pdf(client, S, emb, f.getvalue(), f.name, ss.sid,
                                     progress=lambda stage, frac: bar.progress(frac, text=stage),
                                     sparse=sparse, vision=reader, share_roles=share)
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
    extras = f", {info.get('equations', 0)} equations, {info.get('figures', 0)} figures" if S.vision else ""
    st.toast(f"{info['name']}: {info['pages']} pages, {info['chunks']} sections{extras} indexed in "
             f"{info['seconds']} s", icon="✅")
    if S.vision and info.get("vision_pages") and not (info.get("equations") or info.get("figures")):
        st.toast("The vision model was unavailable, so equations and figures were indexed as plain text.", icon="⚠️")
    st.rerun()


def documents_section(docs: list[dict]) -> None:
    st.subheader("Documents")
    if not docs:
        st.caption("No documents yet. Upload a PDF to start.")
        return
    for d in docs:
        mine = d["owner"] == ss.sid
        shared = [a.removeprefix("role:") for a in d.get("access") or []]
        left, right = st.columns([5, 1], vertical_alignment="center")
        tag = ("Your upload" + (f" · shared with {', '.join(shared)}" if shared else "")) if mine else \
              ("Sample" if d["owner"] == PUBLIC else f"Shared with {', '.join(shared)}")
        extra = "".join(f" · {d[k]} {k}" for k in ("equations", "figures") if d.get(k))
        left.markdown(f"{'📄' if mine else '📘'} **{d['name']}**  \n"
                      f"<small>{tag} · {d['pages']} pages · {d['chunks']} sections{extra}</small>", unsafe_allow_html=True)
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


def new_chat() -> None:
    ss.messages = []
    ss.chat_id = None                              # a new id is made when the first question is asked


def open_chat(chat_id: str) -> None:
    c = store.load_chat(client, S, ss.sid, chat_id)
    if c:
        ss.messages, ss.chat_id, ss.chat_started = c["messages"], chat_id, c["uploaded_at"]


def remove_chat(chat_id: str) -> None:
    store.delete_chat(client, S, ss.sid, chat_id)
    if ss.get("chat_id") == chat_id:
        new_chat()


def team_section() -> None:
    """RBAC demo: a team code grants a role; documents shared with that role become visible."""
    if not S.team_codes:
        return
    with st.expander("Team access" + (f" · {', '.join(ss.roles)}" if ss.roles else "")):
        code = st.text_input("Team code", type="password", key="team-code",
                             help="A code from your team gives access to documents shared with that team.")
        if code:
            role = S.team_codes.get(code.strip())
            if role and role not in ss.roles:
                ss.roles.append(role)
                st.rerun()
            elif not role:
                st.caption("That code is not valid.")


def usage_section() -> None:
    u = ss.usage
    if not u["questions"]:
        return
    with st.expander("Usage this session"):
        answered = max(1, u["questions"] - u["cached"])
        st.markdown(f"Questions: **{u['questions']}** ({u['cached']} from cache)  \n"
                    f"Average answer time: **{u['total_ms'] / answered / 1000:.1f} s**  \n"
                    f"LLM tokens used: **{u['tokens']:,}**")


@st.cache_data(show_spinner=False)
def load_evaluation() -> dict | None:
    import json
    from pathlib import Path
    f = Path(__file__).parent / "eval" / "results.json"
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def evaluation_section() -> None:
    """Latest offline evaluation (scripts/evaluate.py): retrieval quality per mode and the answer error taxonomy."""
    ev = load_evaluation()
    if not ev:
        return
    repo = secret("GITHUB_URL") or "https://github.com/Mallikarjuna-RS/RAG"
    with st.expander("Evaluation results"):
        rows = ["| Retrieval | Hit@1 | Hit@5 |", "|---|---|---|"]
        for mode, r in ev.get("retrieval", {}).items():
            rows.append(f"| {mode} | {r['hit@1']:.0%} | {r['hit@5']:.0%} |")
        st.markdown("\n".join(rows))
        answers = ev.get("answers") or []
        if answers:
            n = len(answers)
            labels = {"correct": "Correct", "correct_refusal": "Correct refusal", "retrieval_miss": "Retrieval miss",
                      "citation_error": "Citation error", "incomplete": "Incomplete", "false_refusal": "False refusal",
                      "hallucination": "Hallucination", "chunking_miss": "Chunking miss", "error": "Error"}
            rows = ["| Answer outcome | Rate |", "|---|---|"]
            for key, label in labels.items():
                k = sum(a["outcome"] == key for a in answers)
                if k or key in ("hallucination", "chunking_miss"):
                    rows.append(f"| {label} | {k / n:.0%} ({k}) |")
            st.markdown("\n".join(rows))
            st.caption(f"{n} gold questions on NIST CSF 2.0 and a research paper, including questions the "
                       f"documents cannot answer. Answer outcomes use hybrid + rerank and are automatic checks; "
                       f"the report includes the manual review.")
        st.caption(f"[Full report and method]({repo}/blob/main/eval/report.md)")


def chats_section() -> None:
    chats = store.list_chats(client, S, ss.sid)
    if not chats:
        return
    st.markdown("**Recent chats**")
    for c in chats[:15]:
        left, right = st.columns([6, 1], vertical_alignment="center")
        left.button(c["title"], key=f"chat-{c['chat_id']}", on_click=open_chat, args=(c["chat_id"],),
                    type="primary" if c["chat_id"] == ss.get("chat_id") else "tertiary", width="stretch")
        right.button("", icon=":material/delete:", key=f"delchat-{c['chat_id']}", help="Delete this chat",
                     on_click=remove_chat, args=(c["chat_id"],))


# after a reload, reopen the most recent chat (chats are kept for ttl_hours), once the browser's id is known
if ss.sid.startswith("v-") and not ss.get("chats_restored"):
    ss.chats_restored = True
    recent = store.list_chats(client, S, ss.sid)
    if recent and not ss.messages:
        open_chat(recent[0]["chat_id"])


with st.sidebar:
    st.title("📄 DocRAG")
    st.caption("Ask questions about PDFs. Every answer cites the section and page it came from.")
    st.button("New chat", icon=":material/edit_square:", on_click=new_chat, width="stretch",
              disabled=not ss.messages, key="new-chat-sidebar")
    chats_section()
    team_section()
    upload_section()
    st.divider()
    docs = store.list_documents(client, S, ss.sid, ss.roles)
    documents_section(docs)
    scope = scope_section(docs) if docs else None
    st.divider()
    usage_section()
    evaluation_section()
    with st.expander("How it works"):
        st.markdown(
            "1. **Parse**: the PDF is read with its headings, sub-sections and tables.\n"
            "2. **See**: pages with equations or figures are read by an NVIDIA vision model, which turns "
            "equations into LaTeX and describes figures.\n"
            "3. **Chunk**: text is split by section; each piece keeps its heading path; tables stay whole.\n"
            "4. **Index**: each piece gets a meaning vector (BAAI bge-base) and a BM25 keyword vector in Qdrant.\n"
            "5. **Retrieve**: hybrid search (keywords + meaning, fused with RRF) finds 20 candidates; a "
            "cross-encoder reranker re-scores them and keeps the best 5. Only documents you may see are searched.\n"
            "6. **Answer**: an NVIDIA LLM answers **only** from those pieces, citing them as [1], [2]...")
    st.caption(f"🔒 Your uploads and chats are visible only to you, stay available in this browser after a "
               f"reload, and are deleted {S.ttl_hours} hours after they were created.")
    st.caption(f"[Source code on GitHub]({secret('GITHUB_URL') or 'https://github.com/Mallikarjuna-RS/RAG'})")
    st.text_input("visitor", key=BRIDGE, label_visibility="collapsed")   # hidden; filled by BRIDGE_JS
    st.html(BRIDGE_JS, unsafe_allow_javascript=True)


# ------------------------------------------------------------------- chat
def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s_ in sources:
            pages = ", ".join(map(str, s_["pages"])) or "?"
            badge = {"equation": " · 🧮 equation", "figure": " · 🖼️ figure", "table": " · table"}.get(s_.get("kind"), "")
            st.markdown(f"**[{s_['n']}] {s_['document']}** · {s_['section']} · page {pages}{badge}")
            if s_.get("kind") == "equation":
                st.markdown(s_["text"])               # rendered LaTeX
            else:
                snippet = s_["text"][:400] + ("…" if len(s_["text"]) > 400 else "")
                st.caption(snippet.replace("$", "\\$"))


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
        r = qa.answer(client, S, emb, llm, question, ss.sid, scope, sparse=sparse, reranker=reranker,
                      roles=ss.roles, fingerprint=",".join(sorted(d["doc_id"] for d in docs)))
        mt = r.get("metrics", {})
        ss.usage["questions"] += 1
        ss.usage["cached"] += bool(mt.get("cached"))
        if not mt.get("cached"):
            ss.usage["total_ms"] += mt.get("total_ms") or 0
            ss.usage["tokens"] += (mt.get("input_tokens") or 0) + (mt.get("output_tokens") or 0)
        r["seconds"] = round(time.time() - t0, 1)
    except Exception as e:  # noqa: BLE001
        log.exception("answer failed")
        reason = type(e).__name__
        if "timeout" in reason.lower() or "timed out" in str(e).lower():
            why = "NVIDIA's language model did not respond in time"
        elif any(c in str(e) for c in ("503", "502", "500", "429")):
            why = "NVIDIA's language model service returned an error"
        else:
            why = "The answer step failed"
        r = {"answer": f"{why} ({reason}). Please try again in a minute.", "sources": []}
    ss.messages.append({"role": "assistant", "content": r["answer"], "sources": r["sources"],
                        "seconds": r.get("seconds"), "metrics": r.get("metrics")})
    save_current_chat()


def save_current_chat() -> None:
    if not ss.get("chat_id"):
        ss.chat_id, ss.chat_started = uuid.uuid4().hex, time.time()
    try:
        store.save_chat(client, S, ss.sid, ss.chat_id, ss.messages, ss.chat_started)
    except Exception:  # noqa: BLE001 - history is a convenience; never break the answer
        log.exception("saving chat failed")


head, btn = st.columns([5, 1], vertical_alignment="bottom")
head.title("Chat with your PDFs")
btn.button("New chat", icon=":material/edit_square:", on_click=new_chat, disabled=not ss.messages,
           key="new-chat-main", width="stretch")
st.caption("Answers come **only** from the documents, with numbered citations to the section and page. "
           "Equations are shown as formatted maths.")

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
                mt = m.get("metrics") or {}
                parts = [f"Answered in {m['seconds']} s"]
                if mt.get("cached"):
                    parts.append("from cache")
                else:
                    if mt.get("retrieve_ms") is not None:
                        parts.append(f"search {mt['retrieve_ms'] / 1000:.1f} s")
                    if mt.get("rerank_ms"):
                        parts.append(f"rerank {mt['rerank_ms'] / 1000:.1f} s")
                    toks = (mt.get("input_tokens") or 0) + (mt.get("output_tokens") or 0)
                    if toks:
                        parts.append(f"{toks:,} tokens")
                st.caption(" · ".join(parts))

if prompt := st.chat_input("Ask a question about your documents", disabled=not docs):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("Searching the documents…"):
        ask(prompt)
    st.rerun()
