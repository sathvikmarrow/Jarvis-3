"""Side-by-side PDF export: each sheet shows the original page on the left and its extracted text on the right,
like the job view in the UI. Synchronous and CPU-bound; call it through asyncio.to_thread.

Text is never shrunk. Text that does not fit the right half is split into two columns with a divider line
(read the left column first, then the right one); if even that is not enough, it continues on extra sheets
that repeat the page image.
"""
from __future__ import annotations

import html
from typing import Any, Dict, List

import fitz  # PyMuPDF

# One sheet = two A4-portrait halves side by side
HALF_W, SHEET_H = 595.0, 842.0
MARGIN, HEAD_H, FOOT_H = 22.0, 34.0, 20.0
COL_GAP = 18.0
TEAL, TEAL_LIGHT, GREY, DIVIDER = (0.043, 0.431, 0.412), (0.933, 0.98, 0.973), (0.45, 0.45, 0.45), (0.6, 0.75, 0.73)

TEXT_CSS = "font-family: sans-serif; font-size: 10.5px; line-height: 1.35; white-space: pre-wrap; color: #111;"

TEXT_BOX = fitz.Rect(HALF_W + MARGIN, HEAD_H + 10, 2 * HALF_W - MARGIN, SHEET_H - FOOT_H - 4)
_COL_W = (TEXT_BOX.width - COL_GAP) / 2
LEFT_COL = fitz.Rect(TEXT_BOX.x0, TEXT_BOX.y0, TEXT_BOX.x0 + _COL_W, TEXT_BOX.y1)
RIGHT_COL = fitz.Rect(TEXT_BOX.x1 - _COL_W, TEXT_BOX.y0, TEXT_BOX.x1, TEXT_BOX.y1)


def build_side_by_side_pdf(pages: List[Dict[str, Any]], title: str) -> bytes:
    """`pages`: dicts with num, status, error, text and image (JPEG bytes or None)."""
    doc = fitz.open()
    scratch = fitz.open()  # for measuring how much text fits, without drawing on the real sheets
    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            sheets = [[_message_html(page)]]
        else:
            sheets = _layout(text.split("\n"), scratch)
        for i, columns in enumerate(sheets):
            sheet = doc.new_page(width=2 * HALF_W, height=SHEET_H)
            _draw_header(sheet, page["num"], continued=i > 0)
            _draw_image(sheet, page.get("image"))
            sheet.draw_rect(TEXT_BOX + (-6, -4, 6, 4), color=None, fill=TEAL_LIGHT)
            if len(columns) == 1:
                sheet.insert_htmlbox(TEXT_BOX, columns[0], scale_low=0)
            else:
                mid = (LEFT_COL.x1 + RIGHT_COL.x0) / 2
                sheet.draw_line((mid, TEXT_BOX.y0), (mid, TEXT_BOX.y1), color=DIVIDER, width=0.8)
                for rect, body in zip((LEFT_COL, RIGHT_COL), columns):
                    sheet.insert_htmlbox(rect, body, scale_low=0)
            sheet.insert_text((MARGIN, SHEET_H - 8), f"{title}  ·  page {page['num']} of {len(pages)}", fontsize=7.5, color=GREY)
    scratch.close()
    data = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return data


def _layout(lines: List[str], scratch: fitz.Document) -> List[List[str]]:
    """Sheets of columns (HTML). One wide column if everything fits, else two columns per sheet."""
    if _fits(lines, TEXT_BOX, scratch):
        return [[_text_html(lines)]]
    columns = []
    while lines:
        n = _max_lines(lines, LEFT_COL, scratch)
        columns.append(_text_html(lines[:n]))
        lines = lines[n:]
    return [columns[i:i + 2] for i in range(0, len(columns), 2)]


def _max_lines(lines: List[str], rect: fitz.Rect, scratch: fitz.Document) -> int:
    """How many leading lines fit in `rect` at full font size (binary search; at least 1 so the loop always ends)."""
    low, high = 1, len(lines)
    while low < high:
        mid = (low + high + 1) // 2
        if _fits(lines[:mid], rect, scratch):
            low = mid
        else:
            high = mid - 1
    return low


def _fits(lines: List[str], rect: fitz.Rect, scratch: fitz.Document) -> bool:
    page = scratch.new_page(width=rect.width + 10, height=rect.height + 10)
    spare, _ = page.insert_htmlbox(fitz.Rect(0, 0, rect.width, rect.height), _text_html(lines), scale_low=1)
    scratch.delete_page(-1)
    return spare >= 0  # -1 means it did not fit at full size


def _text_html(lines: List[str]) -> str:
    return f'<div style="{TEXT_CSS}">{html.escape(chr(10).join(lines))}</div>'


def _message_html(page: Dict[str, Any]) -> str:
    if page["status"] == "blank":
        return '<p style="color:#777">Blank page — no text.</p>'
    if page["status"] == "failed":
        return f'<p style="color:#b42318">This page failed: {html.escape(page.get("error") or "unknown error")}</p>'
    return f'<p style="color:#777">No text yet (status: {html.escape(page["status"])}).</p>'


def _draw_header(sheet: fitz.Page, num: int, continued: bool) -> None:
    sheet.draw_rect(fitz.Rect(0, 0, 2 * HALF_W, HEAD_H), color=None, fill=TEAL)
    sheet.insert_text((MARGIN, 22), f"Page {num}  ·  Original page", fontsize=11, color=(1, 1, 1))
    label = "Extracted text (continued)" if continued else "Extracted text"
    sheet.insert_text((HALF_W + MARGIN, 22), label, fontsize=11, color=(1, 1, 1))
    sheet.draw_line((HALF_W, HEAD_H + 8), (HALF_W, SHEET_H - FOOT_H), color=(0.82, 0.86, 0.86), width=0.8)


def _draw_image(sheet: fitz.Page, image: Any) -> None:
    box = fitz.Rect(MARGIN, HEAD_H + 10, HALF_W - MARGIN, SHEET_H - FOOT_H - 4)
    if image:
        sheet.insert_image(box, stream=image, keep_proportion=True)
    else:
        sheet.insert_text((box.x0, box.y0 + 20), "Page image not available", fontsize=10, color=GREY)
