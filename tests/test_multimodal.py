"""Offline tests for hybrid (BM25 + dense) search, multimodal ingestion and the chat UI additions."""
import os
import time
import sys
import tempfile
from pathlib import Path

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["RAG_FAKE"] = "1"

from rag import ingest, qa, store, vision        # noqa: E402
from rag.config import PUBLIC, Settings         # noqa: E402
from rag.models import FakeSparse, get_embeddings, get_llm  # noqa: E402


def make_paper() -> bytes:
    """A small two-page 'paper': numbered display equations on page 1, a figure (image + caption) on page 2."""
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "2. Reaction diffusion model", fontsize=14)
    p1.insert_text((72, 110), "The substrate concentration S obeys a steady reaction diffusion equation.", fontsize=10)
    p1.insert_text((100, 150), "d2S/dx2 = phi^2 S / (1 + alpha S)", fontsize=10)
    p1.insert_text((500, 150), "(4)", fontsize=10)
    p1.insert_text((72, 190), "The current is proportional to the flux of product at the electrode surface.", fontsize=10)
    p2 = doc.new_page()
    p2.insert_text((72, 72), "5. Results", fontsize=14)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 120), 0)
    pix.clear_with(200)
    p2.insert_image(pymupdf.Rect(72, 100, 472, 340), pixmap=pix)
    p2.insert_text((72, 360), "Fig. 3. Concentration profiles for increasing Thiele modulus.", fontsize=9)
    p2.insert_text((72, 400), "Higher Thiele modulus lowers the substrate concentration near the electrode.", fontsize=10)
    return doc.tobytes()


def fake_vlm(_img: str) -> dict:
    return {"equations": [{"number": "4", "latex": r"\frac{d^2 S}{d\chi^2} = \frac{\varphi^2 S}{1 + \alpha S}",
                           "meaning": "Steady-state reaction-diffusion balance for the substrate."}],
            "figures": [{"label": "Fig. 3", "description": "Substrate concentration versus distance; curves fall "
                                                           "as the Thiele modulus increases."}]}


@pytest.fixture(scope="module")
def env():
    old = os.environ.get("QDRANT_PATH")
    os.environ["QDRANT_PATH"] = tempfile.mkdtemp()
    s = Settings()
    emb, name = get_embeddings(s)
    client = store.get_client(s)
    store.ensure_collections(client, s, name, len(emb.embed_query("x")))
    yield s, client, emb, get_llm(s), FakeSparse()
    client.close()
    if old is not None:
        os.environ["QDRANT_PATH"] = old


def test_page_selection_finds_equation_and_figure_pages():
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(make_paper())
    doc = pymupdf.open(f.name)
    assert vision.select_pages(doc, 20) == [0, 1]
    assert all(len(b) <= vision.MAX_B64 for b in vision.page_images(doc[0]))


def test_vlm_json_is_parsed_tolerantly():
    assert vision.parse_json('<think>hmm</think>```json\n{"equations": [], "figures": []}\n```')["figures"] == []
    # single backslashes, as models often write them: JSON would turn \f, \t, \n, \r, \b into control characters
    raw = r'{"equations": [{"number": "1", "latex": "\frac{a}{b} + \theta \nu \rho \beta", "meaning": "x"}]}'
    assert vision.parse_json(raw)["equations"][0]["latex"] == r"\frac{a}{b} + \theta \nu \rho \beta"
    ok = r'{"equations": [{"number": "1", "latex": "\\frac{a}{b}", "meaning": "caf\u00e9"}]}'
    assert vision.parse_json(ok)["equations"][0]["latex"] == r"\frac{a}{b}"
    assert vision.parse_json("no json here") == {}


def test_multimodal_ingest_adds_equation_and_figure_chunks(env):
    s, client, emb, llm, sparse = env

    def reader(path, doc_id, sections, progress):
        return vision.describe_pdf(path, doc_id, sections, s, ask=fake_vlm, progress=progress)

    info = ingest.ingest_pdf(client, s, emb, make_paper(), "paper.pdf", "visitor-mm", sparse=sparse, vision=reader)
    assert info["equations"] == 1 and info["figures"] == 1
    r = qa.answer(client, s, emb, llm, "What does equation (4) express for the substrate?", "visitor-mm",
                  sparse=sparse)
    kinds = {src["kind"] for src in r["sources"]}
    assert "equation" in kinds
    eq = next(src for src in r["sources"] if src["kind"] == "equation")
    assert "$$" in eq["text"] and "\\frac" in eq["text"]


def test_vision_failure_keeps_text_index(env):
    s, client, emb, _, sparse = env

    def broken(_img):
        raise RuntimeError("service down")

    def reader(path, doc_id, sections, progress):
        return vision.describe_pdf(path, doc_id, sections, s, ask=broken, progress=progress)

    info = ingest.ingest_pdf(client, s, emb, make_paper(), "paper2.pdf", "visitor-down", sparse=sparse, vision=reader)
    assert info["chunks"] > 0 and info["equations"] == 0 and info["vision_failed"] > 0


def test_hybrid_search_respects_privacy(env):
    s, client, emb, llm, sparse = env
    r = qa.answer(client, s, emb, llm, "Thiele modulus concentration", "someone-else", sparse=sparse)
    assert all(src["document"] not in ("paper.pdf", "paper2.pdf") for src in r["sources"])


def test_math_delimiters_are_normalised():
    out = qa.normalise_math(r"Inline \(x^2\) and display \[ \frac{a}{b} \]")
    assert "$x^2$" in out and "$$\n\\frac{a}{b}\n$$" in out


def test_new_chat_button_clears_conversation():
    from streamlit.testing.v1 import AppTest
    old = os.environ.get("QDRANT_PATH")
    os.environ["QDRANT_PATH"] = tempfile.mkdtemp()
    s = Settings()
    emb, name = get_embeddings(s)
    client = store.get_client(s)
    store.ensure_collections(client, s, name, len(emb.embed_query("x")))
    ingest.ingest_pdf(client, s, emb, make_paper(), "Sample.pdf", PUBLIC, sparse=FakeSparse())
    client.close()
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    at.chat_input[0].set_value("What happens at higher Thiele modulus?").run()
    assert len(at.chat_message) == 2
    at.button(key="new-chat-main").click().run()
    assert not at.exception and len(at.chat_message) == 0
    if old is not None:
        os.environ["QDRANT_PATH"] = old


def test_chat_history_is_private_and_expires(env):
    s, client, *_ = env
    msgs = [{"role": "user", "content": "What is the Thiele modulus?"},
            {"role": "assistant", "content": "It compares reaction and diffusion rates [1].", "sources": []}]
    store.save_chat(client, s, "visitor-chat", "c1", msgs, created_at=time.time())
    store.save_chat(client, s, "visitor-chat", "old", msgs, created_at=time.time() - 25 * 3600)
    titles = [c["title"] for c in store.list_chats(client, s, "visitor-chat")]
    assert titles == ["What is the Thiele modulus?"]                   # expired chat not listed
    assert store.load_chat(client, s, "visitor-chat", "c1")["messages"] == msgs
    assert store.load_chat(client, s, "intruder", "c1") is None         # private
    assert not store.delete_chat(client, s, "intruder", "c1")
    store.cleanup_expired(client, s)
    assert store.load_chat(client, s, "visitor-chat", "old") is None   # removed after 24 hours
    assert store.delete_chat(client, s, "visitor-chat", "c1")
    assert store.list_chats(client, s, "visitor-chat") == []
