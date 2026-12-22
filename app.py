"""Modern Streamlit Flag Recognizer with Home, Flag Scanner, and History views.

Keeps drag-and-drop support (PNG, JPG, JPEG, WEBP, AVIF, SVG via resvg-py) and
image URL fetching, adds a CSS laser scanning animation, comprehensive
shared/co-used flag alias callouts, and persistent local scan history.
"""

from __future__ import annotations

import base64
import hashlib
import html
import importlib
import io
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "flag_model.keras"
LABELS_PATH = BASE_DIR / "labels.json"
PROTOTYPES_PATH = BASE_DIR / "ood_prototypes.npz"
ALIASES_PATH = BASE_DIR / "aliases.json"
HISTORY_DIR = BASE_DIR / "history"
HISTORY_FILE = BASE_DIR / "scan_history.json"

WHITE_BG_RGBA = (255, 255, 255, 255)
TOP_K = 3
SUPPORTED_TYPES = ["png", "jpg", "jpeg", "webp", "avif", "svg"]
MAX_URL_BYTES = 15 * 1024 * 1024  # 15 MB safety limit
MAX_HISTORY_ITEMS = 200

# Comprehensive shared / co-used flag aliases matched to exact primary names in labels.json.
SHARED_FLAG_ALIASES: dict[str, list[str]] = {
    "Norway": ["Bouvet Island", "Svalbard and Jan Mayen"],
    "France": [
        "Saint Martin",
        "Saint Barthélemy (official)",
        "French Guiana (official)",
        "Réunion (official)",
        "Guadeloupe (official)",
        "Martinique (official)",
        "Mayotte (official)",
    ],
    "United States": ["U.S. Minor Outlying Islands"],
    "Australia": [
        "Heard Island and McDonald Islands",
        "Ashmore and Cartier Islands",
        "Coral Sea Islands",
    ],
    "Caribbean Netherlands": ["Bonaire", "Sint Eustatius", "Saba"],
    "French Southern and Antarctic Lands": ["French Southern Territories"],
    "Macau": ["Macao"],
    "New Zealand": ["Tokelau (co-official)", "Ross Dependency"],
    "United Kingdom": ["Akrotiri and Dhekelia"],
    "Denmark": ["Greenland (sovereign flag)", "Faroe Islands (sovereign flag)"],
    "Netherlands": ["Caribbean Netherlands (sovereign flag)"],
}

try:
    _resvg_py: Any = importlib.import_module("resvg_py")
except ImportError:
    _resvg_py = None

HAS_RESVG = _resvg_py is not None


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Global dark modern canvas */
.stApp {
    background: radial-gradient(circle at 18% 10%, #172554 0%, #0b1120 48%, #070b14 100%);
    color: #f1f5f9;
}
.block-container {
    max-width: 1060px;
    padding-top: 4.25rem;
    padding-bottom: 3rem;
}

/* Sidebar refinement */
section[data-testid="stSidebar"] {
    background: #0d1526;
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

/* Brand header strip */
.brand-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin-bottom: 0.75rem;
}
.brand-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 14px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.30);
    color: #7dd3fc;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* Navigation buttons */
div[data-testid="stHorizontalBlock"] button[kind="primary"] {
    background: linear-gradient(135deg, #0284c7, #38bdf8) !important;
    border: 1px solid rgba(125, 211, 252, 0.5) !important;
    color: #04101f !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    box-shadow: 0 8px 24px rgba(56, 189, 248, 0.25);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stHorizontalBlock"] button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 28px rgba(56, 189, 248, 0.38);
}
div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
    background: rgba(30, 41, 59, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    color: #e2e8f0 !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    transition: border-color 0.15s ease, background 0.15s ease;
}
div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
    border-color: rgba(56, 189, 248, 0.55) !important;
    background: rgba(30, 41, 59, 0.96) !important;
}

/* Hero card */
.hero-card {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.88), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 24px;
    padding: 44px 36px;
    text-align: center;
    box-shadow: 0 28px 70px rgba(0, 0, 0, 0.42);
    margin: 14px 0 24px;
}
.hero-title {
    font-size: 2.85rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.12;
    margin: 14px 0 12px;
    background: linear-gradient(90deg, #f8fafc 0%, #bae6fd 55%, #6ee7b7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 1.06rem;
    max-width: 640px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Stat & feature cards */
.stat-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 20px 22px;
    text-align: center;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
    margin-bottom: 12px;
}
.stat-value {
    font-size: 2rem;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -0.02em;
}
.stat-label {
    color: #94a3b8;
    font-size: 0.85rem;
    margin-top: 4px;
}

.step-card {
    background: rgba(30, 41, 59, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 22px;
    height: 100%;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.22);
}
.step-num {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 999px;
    padding: 3px 10px;
    margin-bottom: 10px;
}
.step-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 6px;
}
.step-desc {
    font-size: 0.89rem;
    color: #94a3b8;
    line-height: 1.5;
}

.section-heading {
    font-size: 1.25rem;
    font-weight: 700;
    color: #f1f5f9;
    margin: 22px 0 12px;
    letter-spacing: -0.01em;
}

/* Uploader polish */
section[data-testid="stFileUploaderDropzone"] {
    background: rgba(15, 23, 42, 0.75) !important;
    border: 2px dashed rgba(56, 189, 248, 0.42) !important;
    border-radius: 16px !important;
    padding: 18px !important;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #38bdf8 !important;
    background: rgba(56, 189, 248, 0.08) !important;
}

/* Scanning animation container */
.scan-wrapper {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 20px;
    padding: 26px 24px 22px;
    text-align: center;
    box-shadow: 0 22px 55px rgba(2, 132, 199, 0.18);
    margin: 18px 0;
}
.scan-frame {
    position: relative;
    display: inline-block;
    max-width: 440px;
    width: 100%;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(56, 189, 248, 0.45);
    background: #0b1120;
    box-shadow: inset 0 0 25px rgba(56, 189, 248, 0.16);
}
.scan-frame img {
    display: block;
    width: 100%;
    max-height: 290px;
    object-fit: contain;
    background: #ffffff;
}
.scan-grid {
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.12) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.12) 1px, transparent 1px);
    background-size: 28px 28px;
    pointer-events: none;
    animation: grid-pulse 1.6s ease-in-out infinite;
}
.scan-laser {
    position: absolute;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, transparent, #38bdf8, #e0f2fe, #34d399, transparent);
    box-shadow: 0 0 18px 4px rgba(56, 189, 248, 0.85), 0 0 32px 6px rgba(52, 211, 153, 0.45);
    animation: laser-sweep 1.35s ease-in-out infinite;
    pointer-events: none;
}
.scan-corner {
    position: absolute;
    width: 22px;
    height: 22px;
    border: 3px solid #38bdf8;
    pointer-events: none;
}
.scan-corner.tl { top: 8px; left: 8px; border-right: none; border-bottom: none; border-radius: 6px 0 0 0; }
.scan-corner.tr { top: 8px; right: 8px; border-left: none; border-bottom: none; border-radius: 0 6px 0 0; }
.scan-corner.bl { bottom: 8px; left: 8px; border-right: none; border-top: none; border-radius: 0 0 0 6px; }
.scan-corner.br { bottom: 8px; right: 8px; border-left: none; border-top: none; border-radius: 0 0 6px 0; }
.scan-status {
    margin-top: 16px;
    font-size: 0.98rem;
    font-weight: 600;
    color: #7dd3fc;
    letter-spacing: 0.01em;
}
.scan-sub {
    margin-top: 4px;
    font-size: 0.82rem;
    color: #94a3b8;
}
@keyframes laser-sweep {
    0%   { top: 0%; opacity: 0.95; }
    50%  { top: calc(100% - 4px); opacity: 1; }
    100% { top: 0%; opacity: 0.95; }
}
@keyframes grid-pulse {
    0%, 100% { opacity: 0.35; }
    50%      { opacity: 0.7; }
}

/* Result cards */
.result-card {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.9), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 18px;
    padding: 24px;
    box-shadow: 0 20px 45px rgba(0, 0, 0, 0.34);
}
.result-card.unknown {
    border-color: rgba(251, 191, 36, 0.45);
    background: linear-gradient(145deg, rgba(69, 26, 3, 0.35), rgba(15, 23, 42, 0.94));
}
.result-eyebrow {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 6px;
}
.result-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
}
.result-country {
    font-size: 2rem;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.conf-pill {
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.9rem;
    font-weight: 700;
    color: #052e16;
    background: linear-gradient(135deg, #34d399, #6ee7b7);
    white-space: nowrap;
}
.conf-pill.warn {
    color: #451a03;
    background: linear-gradient(135deg, #fbbf24, #fde68a);
}
.alias-callout {
    margin-top: 14px;
    padding: 11px 14px;
    border-radius: 12px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #bae6fd;
    font-size: 0.88rem;
    line-height: 1.45;
}
.alias-callout strong {
    color: #f0f9ff;
}
.bars-title {
    margin-top: 18px;
    margin-bottom: 10px;
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
}
.bar-row {
    margin-bottom: 11px;
}
.bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.9rem;
    margin-bottom: 5px;
    color: #e2e8f0;
}
.bar-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: rgba(2, 6, 23, 0.75);
    overflow: hidden;
    border: 1px solid rgba(148, 163, 184, 0.1);
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0284c7, #38bdf8);
}
.bar-fill.top {
    background: linear-gradient(90deg, #059669, #34d399);
}
.preview-card {
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 18px;
    padding: 14px;
    text-align: center;
}
.preview-card img {
    width: 100%;
    max-height: 280px;
    object-fit: contain;
    border-radius: 10px;
    background: #ffffff;
}
.meta-caption {
    margin-top: 10px;
    color: #94a3b8;
    font-size: 0.79rem;
    word-break: break-word;
}

/* History grid cards */
.history-card {
    background: rgba(30, 41, 59, 0.68);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 12px;
    margin-bottom: 14px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.25);
}
.history-thumb {
    width: 100%;
    height: 126px;
    object-fit: contain;
    border-radius: 10px;
    background: #ffffff;
    margin-bottom: 10px;
}
.history-country {
    font-size: 1rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.history-badge {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 999px;
    background: rgba(52, 211, 153, 0.16);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.32);
    margin-bottom: 6px;
}
.history-badge.unknown {
    background: rgba(251, 191, 36, 0.16);
    color: #fcd34d;
    border-color: rgba(251, 191, 36, 0.35);
}
.history-alias {
    font-size: 0.74rem;
    color: #7dd3fc;
    margin-bottom: 5px;
    line-height: 1.35;
}
.history-meta {
    font-size: 0.73rem;
    color: #94a3b8;
    line-height: 1.35;
    word-break: break-all;
}
.empty-state {
    text-align: center;
    padding: 42px 20px;
    border-radius: 18px;
    background: rgba(15, 23, 42, 0.6);
    border: 1px dashed rgba(148, 163, 184, 0.25);
    color: #94a3b8;
    margin-top: 12px;
}
</style>
"""


# ---------------------------------------------------------------------------
# Helpers: SVG, Decoding, Preprocessing, Model Loading, History
# ---------------------------------------------------------------------------
def format_country_name(label: str) -> str:
    return label.replace("_", " ")


def _image_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def _render_svg_to_png(raw_bytes: bytes, target_width: int = 640) -> bytes:
    """Render SVG bytes to PNG bytes on a white background without system Cairo/GTK."""
    if _resvg_py is None:
        raise RuntimeError("No working SVG renderer installed (install `resvg-py`).")
    svg_text = raw_bytes.decode("utf-8-sig")
    return bytes(
        _resvg_py.svg_to_bytes(
            svg_string=svg_text,
            background="white",
            width=target_width,
        )
    )


def _load_labels_only() -> list[str]:
    if not LABELS_PATH.exists():
        return []
    try:
        return json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:  # noqa: BLE001
        return []


def save_scan_to_history(
    display_img: Image.Image,
    country: str,
    confidence: float,
    shared_aliases: list[str],
    source_name: str,
    detected_format: str,
    is_unknown: bool,
    max_cos: float | None,
) -> dict[str, Any]:
    """Persist a scan entry and thumbnail image locally in scan_history.json & history/."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    entry_id = f"{ts.strftime('%Y%m%d_%H%M%S')}_{hashlib.sha256(f'{time.time_ns()}{source_name}'.encode()).hexdigest()[:6]}"
    thumb_path = HISTORY_DIR / f"{entry_id}.png"

    thumb = display_img.copy()
    thumb.thumbnail((300, 200), Image.Resampling.BICUBIC)
    thumb.save(thumb_path, format="PNG")

    entry: dict[str, Any] = {
        "id": entry_id,
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "country": country,
        "confidence": round(confidence, 6),
        "shared_aliases": shared_aliases,
        "source": source_name,
        "format": detected_format,
        "is_unknown": is_unknown,
        "max_cos": round(max_cos, 4) if max_cos is not None else None,
        "thumbnail": f"history/{thumb_path.name}",
    }

    history = load_history()
    history.insert(0, entry)
    history = history[:MAX_HISTORY_ITEMS]
    HISTORY_FILE.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return entry


def clear_history() -> None:
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()
    if HISTORY_DIR.exists():
        for item in HISTORY_DIR.iterdir():
            if item.is_file():
                try:
                    item.unlink()
                except OSError:
                    pass


def _thumbnail_data_url(rel_path: str) -> str | None:
    if not rel_path:
        return None
    full = BASE_DIR / rel_path
    if not full.exists():
        return None
    try:
        encoded = base64.b64encode(full.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except OSError:
        return None


@st.cache_resource(show_spinner="Loading flag recognition model...")
def load_artifacts(
    model_mtime: float = 0.0,
    proto_mtime: float = 0.0,
    aliases_mtime: float = 0.0,
) -> dict[str, Any]:
    """Load the Keras model, labels, OOD prototypes, and aliases once (auto-reloads on change)."""
    model = keras.models.load_model(MODEL_PATH, safe_mode=True, compile=False)
    labels: list[str] = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    input_shape = model.input_shape
    img_size = int(input_shape[1]) if input_shape and input_shape[1] else 224

    gap_layer = None
    try:
        gap_layer = model.get_layer("gap")
    except ValueError:
        pass

    dual_model = (
        keras.Model(
            inputs=model.input,
            outputs={"probs": model.output, "embedding": gap_layer.output},
            name="flag_dual_inference",
        )
        if gap_layer is not None
        else None
    )

    centroids = None
    color_templates = None
    default_threshold = 0.60
    if PROTOTYPES_PATH.exists():
        data = np.load(PROTOTYPES_PATH, allow_pickle=True)
        centroids = data["centroids"].astype(np.float32)
        default_threshold = float(data["threshold"])
        if "color_templates" in data:
            color_templates = data["color_templates"].astype(np.float32)

    aliases: dict[str, list[str]] = {k: list(v) for k, v in SHARED_FLAG_ALIASES.items()}
    if ALIASES_PATH.exists():
        raw_aliases: dict[str, list[str]] = json.loads(ALIASES_PATH.read_text(encoding="utf-8"))
        for key, vals in raw_aliases.items():
            pretty = format_country_name(key)
            existing = aliases.get(pretty, [])
            merged = list(dict.fromkeys([*vals, *existing]))
            aliases[pretty] = merged

    return {
        "model": model,
        "dual_model": dual_model,
        "labels": labels,
        "img_size": img_size,
        "centroids": centroids,
        "color_templates": color_templates,
        "default_threshold": default_threshold,
        "aliases": aliases,
    }


def _looks_like_svg(raw_bytes: bytes, filename: str) -> bool:
    if filename.lower().endswith(".svg"):
        return True
    head = raw_bytes[:512].lstrip().lower()
    return head.startswith(b"<svg") or (
        head.startswith(b"<?xml") and b"<svg" in raw_bytes[:2048].lower()
    )


def decode_image_bytes(
    raw_bytes: bytes,
    filename: str,
) -> tuple[Image.Image | None, str | None, str | None]:
    """Decode raw bytes safely into a PIL Image. Returns (image, format, error_msg)."""
    if not raw_bytes:
        return None, None, "The uploaded file appears to be empty. Please try another flag image."

    if _looks_like_svg(raw_bytes, filename):
        if not HAS_RESVG:
            return (
                None,
                "SVG",
                "SVG vector support requires `resvg-py`. Install it with "
                "`pip install resvg-py`, or export the flag as PNG, JPG, WEBP, or AVIF.",
            )
        try:
            png_bytes = _render_svg_to_png(raw_bytes, target_width=640)
            with Image.open(io.BytesIO(png_bytes)) as img:
                img.load()
                return img.copy(), "SVG", None
        except Exception:  # noqa: BLE001
            return (
                None,
                "SVG",
                "Couldn't render that SVG file. It may be malformed, empty, or use "
                "unsupported external references. Try exporting it as PNG, JPG, or WEBP.",
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            detected_format = img.format or Path(filename).suffix.lstrip(".").upper() or "IMAGE"
            return img.copy(), detected_format, None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return (
            None,
            None,
            "Couldn't decode this image. It may be corrupted, incomplete, or saved in an "
            "unsupported web format (for example, an HTML page saved as an image). "
            "Try saving it as **PNG, JPG, WEBP, or AVIF** and dropping it in again.",
        )


def fetch_image_from_url(url: str) -> tuple[bytes | None, str, str | None]:
    """Safely download image bytes from an HTTP/HTTPS URL."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None, "", "Please enter a valid `http://` or `https://` image URL."

    filename = Path(parsed.path).name or "web_image"
    try:
        resp = requests.get(
            cleaned,
            timeout=12,
            stream=True,
            headers={"User-Agent": "Mozilla/5.0 (FlagRecognizer Streamlit App)"},
        )
        resp.raise_for_status()
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > MAX_URL_BYTES:
                return None, filename, "That remote image is larger than 15 MB. Please download and resize it first."
            chunks.append(chunk)
        return b"".join(chunks), filename, None
    except requests.RequestException:
        return (
            None,
            filename,
            "Couldn't download an image from that URL. Right-click the flag image in your "
            "browser, choose **Copy image address** (or **Save image as...**), and try again.",
        )


def preprocess_image(
    img: Image.Image,
    img_size: int,
) -> tuple[Image.Image, np.ndarray, str]:
    """Convert any RGBA, P-mode, grayscale, or other mode to RGB on a white background."""
    img = ImageOps.exif_transpose(img)
    original_mode = img.mode

    if original_mode in ("RGBA", "LA", "PA", "P"):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, WHITE_BG_RGBA)
        rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
    elif original_mode in ("I;16", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        hi, lo = float(arr.max()), float(arr.min())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        rgb = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB")
    else:
        rgb = img.convert("RGB")

    # Aspect-ratio-preserving letterboxing onto pure white so rectangular flags
    # (e.g., 1:2 Pitcairn Islands vs 3:2 Georgia/TF) are never distorted/stretched.
    letterboxed = ImageOps.pad(
        rgb,
        (img_size, img_size),
        method=Image.Resampling.BICUBIC,
        color=(255, 255, 255),
        centering=(0.5, 0.5),
    )
    batch = np.expand_dims(np.asarray(letterboxed, dtype=np.float32), axis=0)
    return rgb, batch, original_mode


def _compute_color_grid(rgb: Image.Image) -> np.ndarray:
    padded = ImageOps.pad(
        rgb,
        (224, 224),
        method=Image.Resampling.BILINEAR,
        color=(255, 255, 255),
        centering=(0.5, 0.5),
    )
    arr = np.asarray(padded.resize((6, 4), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return arr.reshape(-1)


def _refine_probs_with_color(
    probs: np.ndarray,
    grid: np.ndarray,
    color_templates: np.ndarray,
    top_k: int = 10,
    sigma: float = 0.04,
    weight: float = 1.0,
) -> np.ndarray:
    k = max(1, min(top_k, len(probs)))
    top_idx = np.argsort(probs)[::-1][:k]
    dists = np.sqrt(np.mean((color_templates[top_idx] - grid[None, :]) ** 2, axis=1))
    log_cnn = np.log(np.maximum(probs[top_idx], 1e-8))
    log_col = -0.5 * (dists / sigma) ** 2
    scores = log_cnn + weight * log_col
    scores -= scores.max()
    sub_probs = np.exp(scores)
    sub_probs /= sub_probs.sum()

    refined = probs.copy() * 0.01
    refined[top_idx] = sub_probs
    refined /= refined.sum()
    return refined


def predict_flag(
    artifacts: dict[str, Any],
    batch: np.ndarray,
    display_img: Image.Image | None = None,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    dual_model = artifacts["dual_model"]
    centroids = artifacts["centroids"]
    color_templates = artifacts.get("color_templates")
    labels = artifacts["labels"]

    if dual_model is not None and centroids is not None:
        out = dual_model.predict(batch, verbose=0)
        probs = out["probs"][0]
        emb = out["embedding"][0].astype(np.float32)
        emb_norm = emb / max(float(np.linalg.norm(emb)), 1e-12)
        cos_sims = emb_norm @ centroids.T
        max_cos = float(cos_sims.max())
        raw_best_idx = int(np.argmax(probs))
    else:
        probs = artifacts["model"].predict(batch, verbose=0)[0]
        cos_sims = None
        max_cos = None
        raw_best_idx = int(np.argmax(probs))

    if color_templates is not None and display_img is not None and len(color_templates) == len(probs):
        probs = _refine_probs_with_color(probs, _compute_color_grid(display_img), color_templates)

    best_idx = int(np.argmax(probs))
    pred_cos = (
        float(cos_sims[best_idx])
        if cos_sims is not None and best_idx < len(cos_sims)
        else (float(cos_sims[raw_best_idx]) if cos_sims is not None else None)
    )

    k = max(1, min(top_k, len(labels)))
    top_indices = np.argsort(probs)[::-1][:k]
    top_preds = [
        (format_country_name(labels[int(idx)]), float(probs[int(idx)]))
        for idx in top_indices
    ]
    return {
        "top_preds": top_preds,
        "max_cos": max_cos,
        "pred_cos": pred_cos,
    }


def get_artifacts() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at `{MODEL_PATH}`. Run `python train.py` first.")
        st.stop()
    if not LABELS_PATH.exists():
        st.error(f"Labels file not found at `{LABELS_PATH}`. Run `python train.py` first.")
        st.stop()
    return load_artifacts(
        MODEL_PATH.stat().st_mtime,
        PROTOTYPES_PATH.stat().st_mtime if PROTOTYPES_PATH.exists() else 0.0,
        ALIASES_PATH.stat().st_mtime if ALIASES_PATH.exists() else 0.0,
    )


# ---------------------------------------------------------------------------
# UI Views
# ---------------------------------------------------------------------------
def _render_html(markup: str, target: Any = st) -> None:
    """Strip leading indentation and blank lines so Markdown never treats HTML as a code block."""
    compact = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    target.markdown(compact, unsafe_allow_html=True)


def render_navigation(current_page: str) -> None:
    _render_html(
        '<div class="brand-row"><span class="brand-pill">🏳️ AI Flag Recognizer &middot; MobileNetV2</span></div>'
    )
    pages = [("Home", "🏠  Home"), ("Flag Scanner", "🔍  Flag Scanner"), ("History", "🕘  History")]
    _, nav_col, _ = st.columns([1, 3, 1])
    with nav_col:
        cols = st.columns(3, gap="small")
        for col, (page_key, label) in zip(cols, pages):
            if col.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if current_page == page_key else "secondary",
                width="stretch",
            ):
                st.session_state["page"] = page_key
                st.rerun()


def render_home_page() -> None:
    labels = _load_labels_only()
    history = load_history()
    total_countries = len(labels)
    total_scans = len(history)

    _render_html(
        """
        <div class="hero-card">
            <span class="brand-pill">Deep Learning &middot; Transfer Learning</span>
            <h1 class="hero-title">Identify Any World Flag in Seconds</h1>
            <p class="hero-subtitle">
                Drop a flag image from your computer or browser — PNG, JPG, WEBP, AVIF, or SVG —
                and our fine-tuned MobileNetV2 classifier identifies the country, flags shared
                territories, rejects non-flags, and saves every scan to your local history.
            </p>
        </div>
        """
    )

    _, cta_col, _ = st.columns([1.2, 1.6, 1.2])
    with cta_col:
        if st.button("🚀  Start Scanning Flags", type="primary", width="stretch"):
            st.session_state["page"] = "Flag Scanner"
            st.rerun()

    _render_html("<div style='height: 16px'></div>")

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        _render_html(
            f"""
            <div class="stat-card">
                <div class="stat-value">{total_countries}</div>
                <div class="stat-label">Supported Countries &amp; Territories</div>
            </div>
            """
        )
    with c2:
        _render_html(
            f"""
            <div class="stat-card">
                <div class="stat-value">{total_scans}</div>
                <div class="stat-label">Scans Saved Locally</div>
            </div>
            """
        )
    with c3:
        _render_html(
            """
            <div class="stat-card">
                <div class="stat-value">6</div>
                <div class="stat-label">Formats: PNG &middot; JPG &middot; WEBP &middot; AVIF &middot; SVG</div>
            </div>
            """
        )

    _render_html('<div class="section-heading">How It Works</div>')
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        _render_html(
            """
            <div class="step-card">
                <span class="step-num">STEP 01</span>
                <div class="step-title">Drop or Paste a Flag</div>
                <div class="step-desc">
                    Drag any image file directly from your desktop or browser (including transparent
                    PNGs and vector SVGs), or paste an image URL.
                </div>
            </div>
            """
        )
    with s2:
        _render_html(
            """
            <div class="step-card">
                <span class="step-num">STEP 02</span>
                <div class="step-title">AI Pattern &amp; Color Scan</div>
                <div class="step-desc">
                    MobileNetV2 analyzes emblems, crosses, and stripes alongside a 6×4 spatial RGB
                    check and embedding similarity guard to reject non-flags.
                </div>
            </div>
            """
        )
    with s3:
        _render_html(
            """
            <div class="step-card">
                <span class="step-num">STEP 03</span>
                <div class="step-title">Results, Aliases &amp; History</div>
                <div class="step-desc">
                    See the top 3 confidence scores, any co-used territories sharing the same flag,
                    and revisit past scans anytime in History.
                </div>
            </div>
            """
        )

    if labels:
        with st.expander(f"Browse all {total_countries} supported flags"):
            st.write(", ".join(format_country_name(c) for c in labels))


def render_scan_animation(display_img: Image.Image, source_name: str) -> None:
    """Display a glowing CSS laser sweep over the flag for ~1.7 seconds."""
    preview = display_img.copy()
    preview.thumbnail((440, 290), Image.Resampling.BICUBIC)
    data_url = _image_to_data_url(preview, fmt="PNG")
    safe_source = html.escape(source_name)

    placeholder = st.empty()
    messages = [
        ("Analyzing colors and patterns...", "Preprocessing image & extracting MobileNetV2 features"),
        ("Matching against flag database...", "Checking 250 classes, shade templates & shared territories"),
    ]
    for status_text, sub_text in messages:
        _render_html(
            f"""
            <div class="scan-wrapper">
                <div class="scan-frame">
                    <img src="{data_url}" alt="Scanning {safe_source}" />
                    <div class="scan-grid"></div>
                    <div class="scan-laser"></div>
                    <div class="scan-corner tl"></div>
                    <div class="scan-corner tr"></div>
                    <div class="scan-corner bl"></div>
                    <div class="scan-corner br"></div>
                </div>
                <div class="scan-status">{html.escape(status_text)}</div>
                <div class="scan-sub">{html.escape(sub_text)}</div>
            </div>
            """,
            target=placeholder,
        )
        time.sleep(0.85)
    placeholder.empty()


def render_scanner_page() -> None:
    artifacts = get_artifacts()
    labels: list[str] = artifacts["labels"]
    img_size: int = artifacts["img_size"]
    has_ood = artifacts["centroids"] is not None and artifacts["dual_model"] is not None
    aliases_map: dict[str, list[str]] = artifacts.get("aliases", SHARED_FLAG_ALIASES)

    with st.sidebar:
        st.subheader("Scanner Settings")
        st.write(f"**Model:** `{MODEL_PATH.name}`")
        st.write(f"**Input size:** `{img_size} × {img_size}` RGB")
        st.write(f"**Classes:** `{len(labels)}`")
        st.write("**Formats:** PNG, JPG, JPEG, WEBP, AVIF, SVG")
        if has_ood:
            st.divider()
            ood_threshold = st.slider(
                "Minimum similarity threshold",
                min_value=0.30,
                max_value=0.90,
                value=float(np.clip(artifacts["default_threshold"], 0.30, 0.90)),
                step=0.01,
                help="Rejects images whose MobileNetV2 embedding sits too far from all known country flags.",
            )
        else:
            ood_threshold = 0.0

    _render_html('<div class="section-heading">Flag Scanner</div>')
    st.caption(
        "Drag and drop a flag image (PNG, JPG, JPEG, WEBP, AVIF, or SVG). "
        "Transparent flags and SVGs are cleanly placed on a white background."
    )

    uploaded_file = st.file_uploader(
        "Drop a flag image here, or click to browse",
        type=SUPPORTED_TYPES,
        help="Supports PNG, JPG, JPEG, WEBP, AVIF, and SVG.",
    )

    with st.expander("Dragging from a browser tab? Paste an image URL instead"):
        image_url = st.text_input(
            "Image URL",
            placeholder="https://flagcdn.com/w640/no.png",
            help="Right-click a flag image in your browser → Copy image address, then paste here.",
        )

    raw_bytes: bytes | None = None
    source_name = ""

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        source_name = uploaded_file.name
    elif image_url.strip():
        with st.spinner("Downloading image from URL..."):
            fetched_bytes, source_name, fetch_err = fetch_image_from_url(image_url)
        if fetch_err:
            st.error(fetch_err)
            return
        raw_bytes = fetched_bytes

    if raw_bytes is None:
        _render_html(
            """
            <div class="empty-state">
                <div style="font-size: 1.6rem; margin-bottom: 6px;">🖼️</div>
                <div>Drop a flag image above or paste a URL to start scanning.</div>
            </div>
            """
        )
        return

    pil_img, detected_format, decode_err = decode_image_bytes(raw_bytes, source_name)
    if decode_err or pil_img is None:
        st.error(decode_err or "Couldn't decode the dropped image.")
        return

    display_img, batch, original_mode = preprocess_image(pil_img, img_size)
    scan_id = f"{hashlib.sha256(raw_bytes).hexdigest()[:16]}:{source_name}"

    if st.session_state.get("last_scan_id") != scan_id:
        render_scan_animation(display_img, source_name)
        result = predict_flag(artifacts, batch, display_img=display_img, top_k=TOP_K)
        st.session_state["last_scan_id"] = scan_id
        st.session_state["last_scan_result"] = result

        best_country, best_conf = result["top_preds"][0]
        max_cos = result["max_cos"]
        is_unknown_initial = bool(has_ood and max_cos is not None and max_cos < ood_threshold)
        shared_for_save = [] if is_unknown_initial else aliases_map.get(best_country, [])
        save_scan_to_history(
            display_img=display_img,
            country="Unknown" if is_unknown_initial else best_country,
            confidence=best_conf,
            shared_aliases=shared_for_save,
            source_name=source_name,
            detected_format=detected_format or "IMAGE",
            is_unknown=is_unknown_initial,
            max_cos=max_cos,
        )
    else:
        result = st.session_state["last_scan_result"]

    top_preds = result["top_preds"]
    max_cos = result["max_cos"]
    pred_cos = result["pred_cos"]
    best_country, best_conf = top_preds[0]
    is_unknown = bool(has_ood and max_cos is not None and max_cos < ood_threshold)

    preview_url = _image_to_data_url(display_img, fmt="PNG")
    mode_note = f"{original_mode} → RGB" if original_mode != "RGB" else "RGB"
    safe_src = html.escape(source_name)
    meta_line = html.escape(
        f"{detected_format} · {mode_note} · {display_img.size[0]}×{display_img.size[1]} → {img_size}×{img_size}"
    )

    col_img, col_pred = st.columns([1, 1.2], gap="large")

    with col_img:
        _render_html(
            f"""
            <div class="preview-card">
                <img src="{preview_url}" alt="{safe_src}" />
                <div class="meta-caption"><strong>{safe_src}</strong><br/>{meta_line}</div>
            </div>
            """
        )

    with col_pred:
        if is_unknown:
            closest_html = "".join(
                f"<div style='color:#cbd5e1;font-size:0.86rem;margin-top:4px;'>"
                f"{idx}. {html.escape(c)} — {p * 100:.2f}%</div>"
                for idx, (c, p) in enumerate(top_preds, start=1)
            )
            _render_html(
                f"""
                <div class="result-card unknown">
                    <div class="result-eyebrow">Out-of-Distribution Check</div>
                    <div class="result-header">
                        <div class="result-country">Unknown Image</div>
                        <span class="conf-pill warn">Not a country flag</span>
                    </div>
                    <div class="alias-callout" style="background:rgba(251,191,36,0.1);border-color:rgba(251,191,36,0.35);color:#fde68a;">
                        Feature similarity (<strong>{max_cos:.3f}</strong>) is below the
                        <strong>{ood_threshold:.2f}</strong> threshold. Try adjusting the
                        similarity slider in the sidebar if this is a heavily waving real photo.
                    </div>
                    <div class="bars-title">Closest visual references (low similarity)</div>
                    {closest_html}
                </div>
                """
            )
        else:
            shared_names = aliases_map.get(best_country, [])
            alias_html = ""
            if shared_names:
                alias_str = html.escape(", ".join(shared_names))
                alias_html = (
                    f'<div class="alias-callout"><strong>Also used by:</strong> {alias_str}</div>'
                )

            bars_html = ""
            for rank, (country, conf) in enumerate(top_preds, start=1):
                pct = conf * 100.0
                width_pct = max(0.8, min(100.0, pct))
                fill_cls = "bar-fill top" if rank == 1 else "bar-fill"
                name_html = f"<strong>{rank}. {html.escape(country)}</strong>" if rank == 1 else f"{rank}. {html.escape(country)}"
                bars_html += (
                    f'<div class="bar-row">'
                    f'<div class="bar-label"><span>{name_html}</span><span>{pct:.2f}%</span></div>'
                    f'<div class="bar-track"><div class="{fill_cls}" style="width:{width_pct:.2f}%"></div></div>'
                    f'</div>'
                )

            sim_html = ""
            if has_ood and max_cos is not None:
                sim_html = (
                    f'<div class="meta-caption" style="text-align:right;">'
                    f'Flag similarity: {max_cos:.3f} (class: {pred_cos:.3f} · threshold: {ood_threshold:.2f})'
                    f'</div>'
                )

            _render_html(
                f"""
                <div class="result-card">
                    <div class="result-eyebrow">Predicted Country / Territory</div>
                    <div class="result-header">
                        <div class="result-country">{html.escape(best_country)}</div>
                        <span class="conf-pill">{best_conf * 100:.2f}% match</span>
                    </div>
                    {alias_html}
                    <div class="bars-title">Top 3 Confidence Scores</div>
                    {bars_html}
                    {sim_html}
                </div>
                """
            )


def render_history_page() -> None:
    history = load_history()

    _render_html('<div class="section-heading">Scan History</div>')

    search_col, btn_col = st.columns([3.2, 1], gap="small")
    query = search_col.text_input(
        "Filter history",
        placeholder="Search by country name, shared territory, or filename...",
        label_visibility="collapsed",
    )
    if btn_col.button("🗑️  Clear History", type="secondary", width="stretch", disabled=not history):
        clear_history()
        st.session_state.pop("last_scan_id", None)
        st.session_state.pop("last_scan_result", None)
        st.rerun()

    if not history:
        _render_html(
            """
            <div class="empty-state">
                <div style="font-size: 1.7rem; margin-bottom: 6px;">🕘</div>
                <div>No scans saved yet. Every flag you analyze in Flag Scanner is saved here automatically.</div>
            </div>
            """
        )
        _, cta, _ = st.columns([1.4, 1.2, 1.4])
        if cta.button("Scan a Flag →", type="primary", width="stretch"):
            st.session_state["page"] = "Flag Scanner"
            st.rerun()
        return

    q = query.strip().lower()
    if q:
        filtered = [
            item for item in history
            if q in item.get("country", "").lower()
            or q in item.get("source", "").lower()
            or any(q in a.lower() for a in item.get("shared_aliases", []))
        ]
    else:
        filtered = history

    st.caption(f"Showing **{len(filtered)}** of **{len(history)}** saved scan(s)")

    if not filtered:
        _render_html(
            f'<div class="empty-state">No scans matched "<strong>{html.escape(query)}</strong>".</div>'
        )
        return

    cols_per_row = 3
    for row_start in range(0, len(filtered), cols_per_row):
        row_items = filtered[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for col, item in zip(cols, row_items):
            with col:
                thumb_url = _thumbnail_data_url(item.get("thumbnail", ""))
                thumb_html = (
                    f'<img class="history-thumb" src="{thumb_url}" alt="{html.escape(item.get("country", ""))}" />'
                    if thumb_url
                    else '<div class="history-thumb" style="display:flex;align-items:center;justify-content:center;color:#64748b;background:#0f172a;">No preview</div>'
                )
                is_unk = bool(item.get("is_unknown", False))
                badge_cls = "history-badge unknown" if is_unk else "history-badge"
                badge_txt = (
                    "Unknown / Not a flag"
                    if is_unk
                    else f"{float(item.get('confidence', 0.0)) * 100:.1f}% match"
                )
                shared = item.get("shared_aliases") or []
                alias_html = (
                    f'<div class="history-alias">Also: {html.escape(", ".join(shared[:3]))}'
                    f'{"..." if len(shared) > 3 else ""}</div>'
                    if shared
                    else ""
                )
                country = html.escape(item.get("country", "Unknown"))
                source = html.escape(item.get("source", ""))
                ts = html.escape(item.get("timestamp", ""))
                fmt = html.escape(item.get("format", ""))
                _render_html(
                    f"""
                    <div class="history-card">
                        {thumb_html}
                        <div class="history-country" title="{country}">{country}</div>
                        <span class="{badge_cls}">{badge_txt}</span>
                        {alias_html}
                        <div class="history-meta">{source} ({fmt})<br/>{ts}</div>
                    </div>
                    """
                )


def main() -> None:
    st.set_page_config(
        page_title="Flag Recognizer",
        page_icon="🏁",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "page" not in st.session_state:
        st.session_state["page"] = "Home"

    current_page: str = st.session_state["page"]
    render_navigation(current_page)

    if current_page == "Home":
        render_home_page()
    elif current_page == "Flag Scanner":
        render_scanner_page()
    else:
        render_history_page()


if __name__ == "__main__":
    main()
