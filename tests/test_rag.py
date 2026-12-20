"""Offline tests (stand-in models, local Qdrant): pytest -q"""
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["RAG_FAKE"] = "1"
os.environ["QDRANT_PATH"] = tempfile.mkdtemp()

from rag import ingest, qa, store            # noqa: E402
from rag.config import PUBLIC, Settings      # noqa: E402
from rag.models import get_embeddings, get_llm  # noqa: E402

DATA = ROOT / "tests" / "data"
A, B = "visitor-aaaa", "visitor-bbbb"


@pytest.fixture(scope="module")
def env():
    s = Settings()
    emb, name = get_embeddings(s)
    client = store.get_client(s)
    store.ensure_collections(client, s, name, len(emb.embed_query("x")))
    yield s, client, emb, get_llm(s)
    client.close()


def up(env, file, owner, name=None):
    s, client, emb, _ = env
    return ingest.ingest_pdf(client, s, emb, (DATA / file).read_bytes(), name or file, owner)


def test_upload_keeps_structure(env):
    info = up(env, "test_doc.pdf", A)
    assert info["pages"] == 3 and info["chunks"] > 5 and info["tables"] >= 1
    s, client, emb, llm = env
    r = qa.answer(client, s, emb, llm, "What was the maximum current density observed?", A)
    assert r["sources"] and "3.1 Current Density" in r["sources"][0]["section"]
    assert "[1]" in r["answer"]


def test_visitors_never_see_each_other(env):
    s, client, emb, llm = env
    up(env, "stress_doc.pdf", B)
    assert {d["owner"] for d in store.list_documents(client, s, B)} <= {B, PUBLIC}
    r = qa.answer(client, s, emb, llm, "maximum current density glucose", B)
    assert all(src["document"] != "test_doc.pdf" for src in r["sources"])


def test_public_sample_visible_to_all(env):
    s, client, emb, _ = env
    up(env, "test_doc.pdf", PUBLIC, "Sample.pdf")
    for v in (A, B, "visitor-new"):
        assert "Sample.pdf" in [d["name"] for d in store.list_documents(client, s, v)]


@pytest.mark.parametrize("file,msg", [("big_120_pages.pdf", "limit is 100"), ("scanned.pdf", "scanned"),
                                      ("locked.pdf", "password")])
def test_bad_files_refused_before_spending_credits(env, file, msg):
    with pytest.raises(ingest.UploadError, match=msg):
        up(env, file, "visitor-limits")


def test_not_a_pdf(env):
    s, client, emb, _ = env
    with pytest.raises(ingest.UploadError, match="not a PDF"):
        ingest.ingest_pdf(client, s, emb, b"hello", "notes.txt", "visitor-limits")


def test_daily_upload_limit(env):
    s, client, emb, _ = env
    small = replace(s, max_uploads_per_day=1)
    ingest.ingest_pdf(client, small, emb, (DATA / "test_doc.pdf").read_bytes(), "a.pdf", "visitor-quota")
    with pytest.raises(ingest.UploadError, match="limit reached"):
        ingest.ingest_pdf(client, small, emb, (DATA / "test_doc.pdf").read_bytes(), "b.pdf", "visitor-quota")


def test_only_owner_can_delete(env):
    s, client, emb, _ = env
    info = up(env, "test_doc.pdf", "visitor-del")
    assert not store.delete_document(client, s, info["doc_id"], "visitor-other")
    assert store.delete_document(client, s, info["doc_id"], "visitor-del")
    assert info["doc_id"] not in [d["doc_id"] for d in store.list_documents(client, s, "visitor-del")]


def test_cleanup_removes_expired_uploads_but_keeps_sample(env):
    s, client, _, _ = env
    store.cleanup_expired(client, replace(s, ttl_hours=0))
    owners = {d["owner"] for v in (A, B) for d in store.list_documents(client, s, v)}
    assert owners == {PUBLIC}


def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    os.environ["QDRANT_PATH"] = tempfile.mkdtemp()      # local Qdrant allows one client per folder
    s = Settings()
    emb, name = get_embeddings(s)
    client = store.get_client(s)
    store.ensure_collections(client, s, name, len(emb.embed_query("x")))
    ingest.ingest_pdf(client, s, emb, (DATA / "test_doc.pdf").read_bytes(), "Sample.pdf", PUBLIC)
    client.close()
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    at.chat_input[0].set_value("What was the maximum current density observed?").run()
    assert not at.exception
    assert at.chat_message[-1].name == "assistant"
    assert any(e.label.startswith("Sources") for e in at.expander)
