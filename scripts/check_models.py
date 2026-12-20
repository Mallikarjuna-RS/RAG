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
print(f"Current setting: NVIDIA_EMBED_MODEL={s.embed_model}\n")
for m in EMBED:
    try:
        v = NVIDIAEmbeddings(model=m, api_key=s.nvidia_api_key, truncate="END").embed_query("test")
        print(f"  OK    {m}  ({len(v)} dims)")
    except Exception as e:
        print(f"  FAIL  {m}  -> {str(e).splitlines()[-1][:90]}")
try:
    r = ChatNVIDIA(model=s.chat_model, api_key=s.nvidia_api_key, max_completion_tokens=64).invoke("Say OK")
    print(f"\n  OK    chat {s.chat_model}")
except Exception as e:
    print(f"\n  FAIL  chat {s.chat_model} -> {str(e).splitlines()[-1][:90]}")
