"""Multimodal ingestion: a vision-language model reads the pages that hold equations or figures.

Plain text extraction garbles mathematics (fractions, sub/superscripts, Greek letters) and cannot see plots.
For each page that has numbered display equations or figures, the page is rendered as overlapping image
tiles (per column on two-column pages) and sent to an NVIDIA-hosted vision model, which returns
  - every display equation as LaTeX, with its number and a one-line meaning, and
  - every figure as a short description (what is plotted, axes, trends).
These become extra chunks (kind "equation" / "figure") that are embedded and searched like text, and the
LaTeX is rendered in the chat. If the vision service is unavailable, the document is still indexed as text.
"""
from __future__ import annotations

import base64
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import pymupdf

from .chunker import Chunk
from .config import Settings

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
EQ_NUMBER = re.compile(r"^\(\d{1,3}[a-z]?\)$")                       # "(12)" alone on a line
FIG_CAPTION = re.compile(r"^(Fig\.|Figure)\s*\d+[a-z]?[.:]\s", re.I)   # "Fig. 3. ..." (a caption, not a reference)
MAX_B64 = 170_000                                                      # inline image limit, with margin
WORKERS = 3                                                            # parallel requests (gentle on rate limits)

PROMPT = """You are reading part of a page from a scientific PDF. Return ONLY a JSON object, no other text:
{"equations": [{"number": "4", "latex": "...", "meaning": "..."}],
 "figures": [{"label": "Fig. 1", "description": "..."}]}
Rules:
- equations: every DISPLAYED (centred, usually numbered) equation that is fully visible in the image.
  "latex": exact LaTeX of the equation, no $ signs, using \\frac, ^, _, \\alpha etc.
  "number": its equation number without brackets, or "" if it has none.
  "meaning": one plain-English sentence saying what the equation expresses.
- figures: every figure or plot fully visible in the image (not text that merely mentions a figure).
  "label": as printed (e.g. "Fig. 4"); "description": 2-4 sentences on what is plotted, the axes and the trend.
- Use empty lists when there are none. Never invent content that is not visible."""


def select_pages(doc: pymupdf.Document, limit: int) -> list[int]:
    """Pages worth sending to the vision model: numbered display equations, a large image, or a vector plot."""
    picked = []
    for p in doc:
        lines = [ln.strip() for ln in p.get_text().splitlines()]
        area = p.rect.width * p.rect.height
        big_image = any((b[2] - b[0]) * (b[3] - b[1]) > 0.03 * area
                        for b in (i["bbox"] for i in p.get_image_info()))
        has_eq = any(EQ_NUMBER.match(ln) for ln in lines)
        has_fig = big_image or len(p.get_drawings()) > 100 or any(FIG_CAPTION.match(ln) for ln in lines)
        if has_eq or has_fig:
            picked.append(p.number)
    return picked[:limit]


def _two_columns(page: pymupdf.Page) -> bool:
    """True when most text blocks are narrower than half the page (typical two-column journal layout)."""
    w = page.rect.width
    blocks = [b for b in page.get_text("blocks") if len(b[4].strip()) > 40]
    if len(blocks) < 4:
        return False
    narrow = sum((b[2] - b[0]) < 0.55 * w for b in blocks)
    left = sum(b[2] <= 0.55 * w for b in blocks)
    right = sum(b[0] >= 0.45 * w for b in blocks)
    return narrow / len(blocks) > 0.7 and left > 0 and right > 0


def _encode(page: pymupdf.Page, clip: pymupdf.Rect, width: int = 1400) -> str:
    quality = 80
    while True:
        z = width / clip.width
        b64 = base64.b64encode(page.get_pixmap(matrix=pymupdf.Matrix(z, z), clip=clip).tobytes(
            "jpeg", jpg_quality=quality)).decode()
        if len(b64) <= MAX_B64 or width <= 600:
            return b64
        width, quality = int(width * 0.85), max(50, quality - 10)


def page_images(page: pymupdf.Page) -> list[str]:
    """Image tiles of a page, as base64 JPEG under the size limit: each column of a two-column page in two
    overlapping halves (sharper text), or the full width in two overlapping halves. Overlap avoids cutting
    an equation at a tile edge; duplicates are merged afterwards."""
    r = page.rect
    cols = [(0.0, 0.52), (0.48, 1.0)] if _two_columns(page) else [(0.0, 1.0)]
    tiles = []
    for x0, x1 in cols:
        for y0, y1 in ((0.0, 0.55), (0.45, 1.0)):
            clip = pymupdf.Rect(r.x0 + x0 * r.width, r.y0 + y0 * r.height, r.x0 + x1 * r.width, r.y0 + y1 * r.height)
            tiles.append(_encode(page, clip, 1000 if len(cols) == 2 else 1400))
    return tiles


LATEX_CMD = re.compile(r'(?<!\\)\\(?=[A-Za-z])(?!u[0-9a-fA-F]{4})')   # single "\" before a letter
STRAY = re.compile(r'(?<!\\)\\(?![\\"/bfnrtu])')                        # single "\" before anything else odd


def parse_json(text: str) -> dict:
    """Tolerant JSON extraction: strips <think> blocks and ``` fences, takes the outermost {...}.

    Models often write LaTeX inside JSON with single backslashes. JSON would silently read \\frac, \\theta,
    \\nu, \\rho, \\beta as escape characters (form feed, tab, newline, ...) and corrupt the equation, so every
    single backslash that starts a letter sequence (except \\uXXXX) is doubled before parsing."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    body = LATEX_CMD.sub(lambda m: "\\\\", text[start:end + 1])
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        try:      # a stray single backslash before a symbol, e.g. "\," or "\{"
            data = json.loads(STRAY.sub(lambda m: "\\\\", body))
        except json.JSONDecodeError:
            return {}
    return data if isinstance(data, dict) else {}


class VisionClient:
    """Calls the first vision model that answers, falling back down the list (hosted models get retired)."""

    def __init__(self, s: Settings):
        self.s = s
        self.models = list(s.vision_models)
        self.working: str | None = None
        self.dead: set[str] = set()
        self.last_error = ""
        self.errors: dict[str, str] = {}

    def _call(self, model: str, b64: str) -> dict:
        import requests
        r = requests.post(API_URL, timeout=150, headers={"Authorization": f"Bearer {self.s.nvidia_api_key}",
                                                         "Accept": "application/json"},
                          json={"model": model, "temperature": 0, "max_tokens": 4096,
                                "messages": [{"role": "user", "content": [
                                    {"type": "text", "text": PROMPT},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}]})
        if r.status_code >= 400:                  # keep NVIDIA's own explanation, not just the status code
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        msg = r.json()["choices"][0]["message"]
        return parse_json(msg.get("content") or "")

    def ask(self, b64: str) -> dict:
        order = ([self.working] if self.working else []) + [m for m in self.models if m != self.working]
        for model in order:
            if model in self.dead:
                continue
            try:
                out = self._call(model, b64)
                self.working = model
                return out
            except Exception as e:  # noqa: BLE001 - retired model, outage, timeout: never retry it, try the next
                self.dead.add(model)
                self.errors[model] = f"{type(e).__name__}: {str(e)[:150]}"
        raise RuntimeError("No vision model answered: " + " | ".join(f"{m} -> {e}" for m, e in self.errors.items()))


def _latex_ok(latex: str) -> bool:
    return bool(latex) and latex.count("{") == latex.count("}") and len(latex) < 2000


def describe_pdf(pdf_path: str, doc_id: str, page_sections: dict[int, list[str]], s: Settings,
                 ask: Callable[[str], dict] | None = None,
                 progress: Callable[[str, float], None] | None = None) -> tuple[list[Chunk], dict]:
    """Returns (equation and figure chunks, stats). Never raises: failures leave the text index intact."""
    doc = pymupdf.open(pdf_path)
    pages = select_pages(doc, s.max_vision_pages)
    stats = {"vision_pages": len(pages), "equations": 0, "figures": 0, "vision_failed": 0, "vision_model": None,
             "vision_error": ""}
    if not pages:
        return [], stats
    client = None
    if ask is None:
        client = VisionClient(s)
        ask = client.ask
    jobs = [(p, img) for p in pages for img in page_images(doc[p])]
    results: list[tuple[int, dict]] = []
    done = 0

    def run(job):
        p, img = job
        if client is not None and len(client.dead) == len(client.models):
            return p, None                    # every model failed: skip the rest instead of waiting on timeouts
        try:
            return p, ask(img)
        except Exception as e:  # noqa: BLE001
            stats["vision_error"] = stats["vision_error"] or str(e)[:600]
            return p, None

    with ThreadPoolExecutor(WORKERS) as pool:
        for p, out in pool.map(run, jobs):
            done += 1
            if progress:
                progress(f"Reading equations and figures ({done}/{len(jobs)} page parts)", done / len(jobs))
            if out is None:
                stats["vision_failed"] += 1
            else:
                results.append((p, out))

    equations: dict[str, tuple[int, dict]] = {}
    figures: dict[str, tuple[int, dict]] = {}
    for p, out in results:          # the halves overlap: keep the fullest version of each item
        for i, eq in enumerate(out.get("equations") or []):
            if not isinstance(eq, dict) or not _latex_ok(str(eq.get("latex", "")).strip()):
                continue
            key = str(eq.get("number") or "").strip("() ") or f"p{p + 1}-{i}"
            if key not in equations or len(str(eq["latex"])) > len(str(equations[key][1]["latex"])):
                equations[key] = (p, eq)
        for i, fig in enumerate(out.get("figures") or []):
            if not isinstance(fig, dict) or not str(fig.get("description", "")).strip():
                continue
            key = re.sub(r"\s+", " ", str(fig.get("label") or f"Figure on page {p + 1}-{i}")).strip().rstrip(".")
            if key not in figures or len(str(fig["description"])) > len(str(figures[key][1]["description"])):
                figures[key] = (p, fig)

    chunks: list[Chunk] = []
    for key, (p, eq) in equations.items():
        path = page_sections.get(p + 1, [])
        latex = str(eq["latex"]).strip().strip("$").strip()
        meaning = str(eq.get("meaning", "")).strip()
        label = f"Equation ({key})" if not key.startswith("p") else "Equation"
        content = f"{label}: {meaning}\n$$\n{latex}\n$$"
        chunks.append(Chunk(id=f"{doc_id}:eq:{key}", kind="equation", section_path=path, section_id=f"eq-{key}",
                            pages=[p + 1], content=content,
                            embed_text=f"{' > '.join(path)}\n{label}. {meaning}\n{latex}"))
    for key, (p, fig) in figures.items():
        path = page_sections.get(p + 1, [])
        desc = str(fig["description"]).strip()
        chunks.append(Chunk(id=f"{doc_id}:fig:{re.sub(r'[^a-z0-9]+', '-', key.lower())}", kind="figure",
                            section_path=path, section_id=f"fig-{key}", pages=[p + 1],
                            content=f"{key}: {desc}", embed_text=f"{' > '.join(path)}\n{key}. {desc}"))
    stats.update(equations=len(equations), figures=len(figures),
                 vision_model=client.working if client else "custom")
    return chunks, stats
