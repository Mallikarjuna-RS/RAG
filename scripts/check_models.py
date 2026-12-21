"""Check which NVIDIA models answer right now with your key (reads NVIDIA_API_KEY from .env).

  python scripts/check_models.py

Prints each embedding model's status and vector size, then tests the chat model.
Put a working embedding model in .env (and in Streamlit secrets) as NVIDIA_EMBED_MODEL=...
Choose it BEFORE indexing: the store remembers which model built it.
"""
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.config import Settings  # noqa: E402  (loads .env)
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings  # noqa: E402

EMBED = ["nvidia/nemotron-3.5-embed-1b", "nvidia/llama-3.2-nv-embedqa-1b-v2",
         "nvidia/llama-3.2-nemoretriever-300m-embed-v1", "nvidia/nv-embedqa-e5-v5", "baai/bge-m3"]
s = Settings()
if not s.nvidia_api_key:
    sys.exit("NVIDIA_API_KEY is missing from .env")
ONLY_VISION = "--vision" in sys.argv          # python scripts/check_models.py --vision
if not ONLY_VISION:
    print(f"Current setting: NVIDIA_EMBED_MODEL={s.embed_model}\n")
for m in ([] if ONLY_VISION else EMBED):
    try:
        v = NVIDIAEmbeddings(model=m, api_key=s.nvidia_api_key, truncate="END").embed_query("test")
        print(f"  OK    {m}  ({len(v)} dims)")
    except Exception as e:
        print(f"  FAIL  {m}  -> {str(e).splitlines()[-1][:90]}")
try:
    if ONLY_VISION:
        raise SystemExit
    r = ChatNVIDIA(model=s.chat_model, api_key=s.nvidia_api_key, max_completion_tokens=64).invoke("Say OK")
    print(f"\n  OK    chat {s.chat_model}")
except SystemExit:
    pass
except Exception as e:
    print(f"\n  FAIL  chat {s.chat_model} -> {str(e).splitlines()[-1][:90]}")


# ---- vision models (for equations and figures): a tiny rendered equation is sent to each candidate
import base64  # noqa: E402

import pymupdf  # noqa: E402

from rag.vision import VisionClient  # noqa: E402

doc = pymupdf.open()
pg = doc.new_page(width=420, height=120)
pg.insert_text((40, 60), "S(x) = cosh(phi x) / cosh(phi)", fontsize=16)
pg.insert_text((360, 60), "(7)", fontsize=16)
img = base64.b64encode(pg.get_pixmap(dpi=150).tobytes("jpeg")).decode()
EXTRA = ["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", "qwen/qwen4-35b-a3b", "moonshotai/kimi-k3.1-pro",
         "google/gemma-3-4b-it"]
print("\nVision models (current setting first):")
for m in list(dict.fromkeys(list(s.vision_models) + EXTRA)):
    try:
        out = VisionClient(s)._call(m, img)
        eqs = out.get("equations") or []
        print(f"  OK    {m}  -> {eqs[0].get('latex') if eqs else 'answered, but found no equation'}")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {m}  -> {str(e)[:160]}")
print("\nPut the working vision models in .env (and Streamlit secrets), best first, e.g.\n"
      "VISION_MODELS=model-a,model-b")
