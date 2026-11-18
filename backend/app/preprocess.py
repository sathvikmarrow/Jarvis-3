"""PDF -> page images, GoodNotes text-layer hints, blank detection and page splitting.

All functions are synchronous and CPU-bound; call them through asyncio.to_thread.
Each call opens its own fitz.Document because PyMuPDF documents must not be shared across threads.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Dict, List, Tuple

import fitz  # PyMuPDF
import numpy as np
from PIL import Image


def page_dimensions(pdf_path: Path) -> List[Dict[str, float]]:
    with fitz.open(pdf_path) as doc:
        return [{"width": p.rect.width, "height": p.rect.height} for p in doc]


def render_page(pdf_path: Path, index: int, dpi: int, image_format: str, jpeg_quality: int) -> Tuple[bytes, str, bool]:
    """Returns (image_bytes, text_layer_hint, is_blank) for the 0-based page index."""
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(index)
        pix = page.get_pixmap(dpi=dpi, alpha=False, annots=True)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        hint = _clean_text_layer(page.get_text("text"))

    return encode_image(image, image_format, jpeg_quality), hint, _looks_blank(image) and not hint


def encode_image(image: Image.Image, image_format: str, jpeg_quality: int) -> bytes:
    buf = io.BytesIO()
    if image_format == "png":
        image.save(buf, format="PNG", optimize=True)
    else:
        image.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue()


def image_mime(data: bytes) -> str:
    return "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"


def split_vertically(image_bytes: bytes, jpeg_quality: int) -> Tuple[bytes, bytes]:
    """Cuts a page into top and bottom halves at the emptiest row near the middle,
    so the cut is unlikely to pass through a line of handwriting."""
    image_format = "png" if image_mime(image_bytes) == "image/png" else "jpeg"
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    cut = _quietest_row(image)
    top, bottom = (image.crop(box) for box in ((0, 0, image.width, cut), (0, cut, image.width, image.height)))
    return encode_image(top, image_format, jpeg_quality), encode_image(bottom, image_format, jpeg_quality)


def render_tiles(pdf_path: Path, index: int, dpi: int, jpeg_quality: int) -> List[bytes]:
    """Four overlapping quarters of the page (top-left, top-right, bottom-left, bottom-right) at a high DPI.
    The ink is vector, so these are genuinely sharper than the page image, not an upscale of it."""
    tiles = []
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(index)
        r = page.rect
        for ty in (0, 1):
            for tx in (0, 1):
                clip = fitz.Rect(r.x0 + r.width * 0.46 * tx, r.y0 + r.height * 0.46 * ty,
                                 r.x0 + r.width * (0.54 + 0.46 * tx), r.y0 + r.height * (0.54 + 0.46 * ty))
                pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False, annots=True)
                tiles.append(encode_image(Image.frombytes("RGB", (pix.width, pix.height), pix.samples), "jpeg", jpeg_quality))
    return tiles


def _clean_text_layer(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _looks_blank(image: Image.Image) -> bool:
    gray = np.asarray(image.convert("L").resize((300, int(300 * image.height / image.width))), dtype=np.int16)
    background = np.median(gray)
    ink_fraction = float(np.mean(np.abs(gray - background) > 40))
    return ink_fraction < 0.002


def _quietest_row(image: Image.Image) -> int:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    row_activity = gray.std(axis=1)
    window = max(5, image.height // 100)
    smoothed = np.convolve(row_activity, np.ones(window) / window, mode="same")
    lo, hi = int(image.height * 0.4), int(image.height * 0.6)
    return lo + int(np.argmin(smoothed[lo:hi]))
