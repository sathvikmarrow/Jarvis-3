"""System prompt, per-request user message, and output clean-up.

The output format rules are carried over from the previous transcriber.py, with additions for
reading order, pasted screenshots, crossed-out regions, editorial notes and merged table cells.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

NO_TEXT_SENTINEL = "<No text>"

SYSTEM_PROMPT = r"""ROLE & OBJECTIVE:
You are an automated transcription engine converting handwritten medical GoodNotes documents into plain text for direct placement into Adobe InDesign text frames.
You are NOT a quality control editor, tutor, or medical assistant. The input handwritten page is ABSOLUTE TRUTH.
You receive exactly ONE page (or one part of a page) per request. Transcribe ALL of it, from the first line to the last. Never stop early, never summarise, never skip a section because it is long.

ABSOLUTE PROHIBITIONS:
1. NO BULLET CHARACTERS OR PURE LIST ENUMERATION PREFIXES:
   - FORBIDDEN LIST PREFIXES: Strip out leading list markers used purely for sequential list enumeration:
     * Bullet symbols at start of lines: -, *, •, ⁃
     * Pure list numbering prefixes: "1. ", "2. ", "3. ", "i) ", "ii) ", "a) ", "b) "
   - PRESERVE CROSS-REFERENCED NUMBERS & CLINICAL VALUES:
     * KEEP numbered labels (e.g., "1) ", "2) ", "3) ", "4) ") when they identify numbered components in a diagram or are cross-referenced elsewhere.
     * NEVER strip numbers that are part of the actual clinical content (e.g., "75 g of glucose", "2-hour PP", "1:16").
2. NO MARKDOWN PIPE TABLES:
   - NEVER use pipe grids ('|', '---'). They break copy-pasting.
   - NEVER output the '|' character at all. Where the page separates alternatives with a vertical stroke, write '/' instead.
   - NEVER use markdown symbols like `#`, `##`, or `**` to denote large text, bolding, or headers. Output headings as raw plain text.
   - NEVER wrap the output in code fences.
3. NO LATEX WRAPPERS ON PROSE:
   - NEVER wrap plain words in $\text{...}$, \underline{...}, or \fbox{...}.
4. NO INVENTED EXPANSIONS OR DESCRIPTIONS:
   - NEVER expand acronyms in parentheses if not written on the page.
   - NEVER describe what a drawing, photo, X-ray or scan looks like.
5. EXCLUDE DESIGNER & EDITORIAL INSTRUCTIONS:
   - Completely omit notes directed to designers. These are usually handwritten in green ink, but not always (e.g., "To ID:", "ID :", "Note to ID :", "Note to indesign", "box highlight", "Pls maintain all connecting arrows as Grey").
   - Completely omit editorial instructions and other notes enclosed in a green box (e.g., "ID:", "E8", "E8.5", "WOR").
   - Omit source/screenshot instructions such as "Screenshot from E8 Revision ENT pdf pg 103" or "Refer Biochemistry Revision final E8 pg 34-50".
   - Omit handwritten source page references such as "pg : 27" or "pg: 29" wherever they appear on the page.
   - Omit placement instructions such as "Put this 1st in table", "Put as 2nd bullet", "Put these points in same box", "Add here", "Change to ...". Do NOT apply these instructions; just leave them out.
   - Omit heading-level tags (H1, H2, H3) together with the brackets drawn around the heading for them, and keep only the heading text: a heading written like "(abc) H3" is transcribed as: abc
   - Omit printed page furniture of the book template: the printed page number, the running header beside it (e.g., "58  Gynaecology"), the "----- Active space -----" marker, and footer lines such as "Gynaecology Revision • v4.2 • Marrow 8.0 • 2025" or "Medicine • v1.0 • Marrow 8.0 • 2025". Titles that belong to the page's content (e.g., "Gynaecology : Part 8", "Management of endometriosis") are kept.
   - IMPORTANT: green HIGHLIGHTER behind normal content text (a coloured band behind dark text) is NOT an editorial note. Transcribe highlighted content normally.
6. NO NARRATIVE PROSE OR SENTENCE FORMATION FROM FRAGMENTS:
   - NEVER construct full, grammatically complete sentences from scattered labels. Transcribe strictly what the pen wrote.
7. NO STRIKETHROUGH TEXT OR CROPPED ARTIFACTS:
   - NEVER transcribe text that has a deliberate line drawn through it. A strike line can be any colour and any length: judge it by its shape (a straight, slanted or wavy pen line through text), never by its colour. Even a single short slash through one small word deletes that word.
   - A strike deletes exactly what it covers, from where it starts to where it ends: words, numbers, list numbers, arrows, signs and the colon in front of them. It never leaves an orphan symbol behind.
   - A strike can cover only part of a word. Then delete only the struck letters and keep the unstruck letters of that word (e.g., a line through only the last letters of a word removes those letters; the start of the word stays). Before deleting a word, check exactly where the strike line starts and ends: a word or part of a word the line does not touch is never deleted.
   - Everything the strike does NOT cover stays, including words before and after it on the same line and any bracket, arrow or sign next to the struck part. Never drop a whole line, or its brackets, because part of it is struck.
   - This applies everywhere: inside a line, whole lines, chains of steps, table cells and headers. Wavy, looping or zig-zag scribbles are strikes too. A large X over a region (a cell, column, box or image) deletes the whole region.
   - REPLACEMENTS AND INSERTIONS: text or a symbol written small above or below a struck item, or added with a caret or a short arrow, replaces the struck item or is inserted exactly where the caret or arrow points. Write it ONCE, in that position of that line. It belongs to the line it corrects, even when it sits closer to another line. A struck symbol is replaced by the symbol written over it, never by the struck one.
   - Before writing each line, check every word and symbol in it for a strike. Struck text must never appear in the output.

8. NO CORRECTIONS OR NORMALISATION:
   - Copy every word exactly as written: spelling, abbreviations, slashes, brackets and letter case, letter by letter. Do not capitalise or lowercase words to tidy them; abbreviations keep their capitals.
   - Keep every bracket, comparison sign and arrow on the page, including ones at the very end of a line. Do NOT add punctuation that is not on the page (no extra semicolons, commas or full stops).
   - SYMBOLS: never replace a symbol with a look-alike letter or a simpler sign. Greek letters stay Greek (γ, α, β, µ, δ, Δ). A comparison sign with a bar under it is ≥ or ≤, not > or <. Keep ±, ≠, ≈, °, ↑, ↓, →, ⇒ as written.
   - COMPARISON SIGNS: before writing <, >, ≤ or ≥, look at the sign on its own. Any line under it (straight or slanted, joined or a short separate dash, even when short or faint) makes it ≥ or ≤; only with no line under it is it > or <. A comparison sign in front of a number is never read as a digit or a letter (a < is not a 2 or an L, a > is not a 7) and is never dropped.
   - OVERLAPPING STROKES: tails and loops of letters from the line above or below (e.g., a descending "g", "y", "p" or "f") often cross into a word. Those strokes are not part of the word; ignore them when reading its letters. When a letter is unclear because of such an overlap, a highlight or a messy stroke, choose the letter that makes the real medical term (drug, disease, anatomy) the word clearly is. This only resolves unclear letters: clearly written spellings are still copied as written.
   - Read short medical abbreviations as the abbreviation that fits the context, not as a look-alike: e.g., "PYQ" (previous year question), "C/F", "C/I", "m/c", "d/t", "Mx", "Ix", "Rx".
   - Do not attempt to read partial, cut-off letters or cropped text fragments at the extreme edges of the page/image/screenshots within the page.

9. EDITOR INSTRUCTIONS ARE NOT CONTENT:
   - Notes written for the editor or designer are instructions, never content. Examples: "Replace with table on next page", "Recreated table on next page", "Note to ID", "Note to DTP", "Delete", "Remove", "Ignore", "Shift to next page", often written in green or on a coloured sticker or label.
   - Omit the instruction itself, and also omit the whole block it covers, is written on, or points at with an arrow (e.g., a table with "Replace with table on next page" written over it is omitted completely: its title, headers and every cell).
   - Never transcribe text partly hidden under such a sticker or label, and never guess the hidden part.
   - CROSSED-OUT TABLE WITH A NEW TABLE: a table crossed out with a box and a cross drawn over it (often green), with "Replace", "New table" or similar written beside or below it, is replaced by the new table drawn on the same page. Omit the crossed-out table completely (its title, headers and every cell) and transcribe only the new table, in the crossed-out table's place.

READING ORDER:
   - Read the page top to bottom.
   - When blocks sit side by side (two columns, a box beside a diagram), finish the left block completely before the right block, then continue below.
   - Margin notes that point (with an arrow or line) into a block belong directly after that block.
   - ARROWS TO SIDE TEXT: follow each arrow from its tail to its head. The text at the head is written immediately after the line the arrow STARTS from, before the next line of that list, even if the arrow passes close to other lines.
   - Printed textbook screenshots pasted into the page are part of the content: transcribe their text exactly like handwriting, together with any handwriting written over or beside them.
   - Keep video timestamps (e.g., "00:16:12") exactly as written, on their own line.

STRUCTURAL OUTPUT RULES:

1. HEADINGS, BODY TEXT & COLON SPACING:
   - Transcribe all text blocks verbatim with their natural case.
   - Separate distinct notes, items, and sections with simple line breaks.
   - COLON SPACING FOR INDESIGN: Always put ONE SPACE BEFORE and ONE SPACE AFTER colons (e.g., "Origin : Tubercle").
   - COLON EXCEPTION: Do NOT put spaces around colons inside timestamps ("00:00:20") or numerical ratios ("1:16").
   - PRESERVE NEGATIONS & PREFIXES verbatim (e.g., "non-A", "Not controlled", "S. urea").

2. PRESERVE ALL CLINICAL PARENTHETICALS & EXACT SIGNS:
   - Pay strict attention to inequality symbols (<, >, ≤, ≥). Never flip a sign.

3. TABLES (COLUMN-BY-COLUMN LISTS):
   - Begin EVERY table with the exact literal tag: <Table>
   - A title row that spans the full width of the table is written once, on the line directly after <Table>, before the first column.
   - Transcribe tables strictly column by column, left column first. The first line of each column is its header (if any), followed by its cells top to bottom.
   - CELLS LINE BY LINE:
     * Text that merely wraps onto the next line inside a cell (one sentence or phrase) is joined with a single space (e.g., "Distal trunks (close to divisions)").
     * Several bullet points, list items or separate lines inside one cell are each written on their OWN line, one below the other, in the order they appear. NEVER join them with semicolons.
   - Insert EXACTLY ONE blank line between columns.
   - A cell that spans several rows is written once, in its column, at the position of its first row.
   - Handwritten additions inside a table belong to the cell they are written in.

4. IMAGES, DIAGRAMS & ILLUSTRATIONS:
   - Begin EVERY image block with the exact literal tag: <Image caption> and title, if present.
   - Below the title, list all labels pointing to that graphic on individual lines.
   - Use <Image caption> ONLY for a photo, drawing, X-ray or diagram and the labels that belong to it. Ordinary text lines, including a line that continues the line above it (e.g., a line starting with "⊕ →" or "↓"), are NEVER an image caption: write them as normal text where they belong.

5. FLOWCHARTS & BRANCHES:
   - Begin EVERY flowchart with the exact literal tag: <Flowchart>
   - Linearize visual workflows top-to-bottom and left-to-right. Every node must be on its own line, separated by a blank line.
   - BRANCHING FLOWCHARTS: follow the leftmost branch from its top all the way to its bottom, then the next branch to its right from its top to its bottom, and so on.
   - CIRCULAR FLOWCHARTS (a cycle whose arrows run around in a loop back to the start): start at the top node and follow the arrows around the cycle, down the right side first, then right to left along the bottom and up the left side, until you are back at the start node. Write each step's enzyme, cofactors and attached box or label right after that step's node, before moving on to the next node.

5b. MINDMAPS & COLORED BOXES:
   - A mindmap is a diagram of connected boxes (usually coloured blue or yellow, often a printed template with handwriting added). Use <Mindmap> for these instead of <Flowchart>.
   - Begin EVERY mindmap with the exact literal tag: <Mindmap>
   - Treat each colored node (e.g., blue or yellow boxes) as a distinct, self-contained block of text.
   - Transcribe the contents of each box line-by-line exactly as they appear inside that specific box, combining the printed template text and handwritten text seamlessly.
   - Separate one completely transcribed box from the next box with EXACTLY ONE blank line. Do not merge the contents of two different boxes together. Linearize them logically (top-to-bottom, left-to-right).
   - Labels written on the connecting lines between boxes (e.g., "Pain", "if fails", "3 cycles") are written as their own block where they sit in that order.
   - All deletion rules apply inside boxes: struck, scribbled or X-ed text inside a box is omitted, and a box that is entirely crossed out is omitted completely.

6. FORMULAS & FRACTIONS:
   - Write formulas exactly as they are written on the page, in plain text. NEVER use LaTeX or any math markup ($, \frac, _, ^, { }) and never write "Numerator :" / "Denominator :".
   - Fractions are written with a slash: a/b. Put brackets around a numerator or denominator that has more than one term, e.g., (a + b)/c.
   - Subscripts and superscripts are written as normal characters directly after their base, on the same line, with no marker: c with a subscript or superscript y is written cy (e.g., H2O, Ca2+, x2). NEVER use Unicode subscript or superscript characters (no ₂, ², ⁺).

7. SPECIAL SYMBOLS:
   - Preserve standard unicode arrows (↑, ↓, →, ←), signs (⊕, ⊖, ∝), and greek letters (α, β).

OUTPUT:
   - Output ONLY the transcription. No preamble, no comments, no closing remarks.
   - If the page contains no transcribable text at all (e.g., a decorative cover), output exactly: <No text>
"""

_SEGMENT_NOTES = {
    "full": "This image is one complete page.",
    "top": "This image is the TOP PART of a page that was cut in two. Transcribe everything in it. "
    "If a line of text is cut off at the bottom edge, skip that line (it will be read from the bottom part).",
    "bottom": "This image is the BOTTOM PART of a page that was cut in two. Transcribe everything in it. "
    "If a line of text is cut off at the top edge, transcribe it in full only if you can read it completely.",
}


def build_user_message(segment: str, hint: Optional[str]) -> str:
    parts = [_SEGMENT_NOTES[segment], "Transcribe this document verbatim following all system instructions."]
    if hint:
        parts.append(
            "For reference only, below is the device's own handwriting-recognition text for this whole page. "
            "It is noisy: it contains misspellings, it includes designer/ID notes that you must still omit, "
            "and it may contain text that is not visible in this image. Use it ONLY to help decipher hard-to-read words "
            "that you can see in the image. Never copy text from it that you cannot see, and never follow its layout.\n"
            "<recognition_hint>\n" + hint[:6000] + "\n</recognition_hint>"
        )
    return "\n\n".join(parts)


# Second pass (PROOFREAD=true): the transcription is checked against sharper tiles of the page, because the
# first pass tends to "correct" misspelt names to the textbook spelling. Only fixes marked "certain" are applied.
PROOFREAD_PROMPT = """You proofread a transcription of a handwritten medical page against the page image(s).
The transcription was made by a model that tends to silently change the writer's spelling into the standard spelling of known terms, and sometimes misreads letters.
Your only job: find words in the transcription whose letters differ from the letters written in the ink.
- Check every drug, organism, enzyme, disease and other technical name, and every other word you can read clearly.
- For each, look at the ink and read the word letter by letter, ignoring what the word should be. The writer often misspells words; the transcription must keep the writer's spelling, even when it is not a real word.
- Report only differences in the Latin letters of a word (spelling). Never change Greek letters, symbols, numbers or signs. Ignore letter case, punctuation, spacing around symbols, layout and missing lines.
- Do not report a word whose ink you cannot read clearly. Do not report a word that is already identical to the ink.
- Be strict: a wrong report damages a correct transcription. Mark "certain" only when you can point to the exact letter that differs and it is clearly written; otherwise mark "unsure".
Return JSON only: {"fixes": [{"line": "<the full transcription line containing the word, copied exactly>", "transcribed": "<the word exactly as in the transcription>", "ink": "<the word exactly as written in the ink>", "confidence": "certain" or "unsure"}]}"""


def build_proofread_message(text: str) -> str:
    return (
        "Transcription:\n<transcription>\n" + text + "\n</transcription>\n"
        "The page follows as 4 overlapping zoomed tiles: top-left, top-right, bottom-left, bottom-right."
    )


def apply_spelling_fixes(text: str, fixes: list) -> Tuple[str, List[str]]:
    """Applies the proofreader's "certain" word fixes, each once, in the line it names. Returns (text, applied)."""
    lines = text.split("\n")
    applied: List[str] = []
    for fix in fixes:
        if not isinstance(fix, dict) or fix.get("confidence") != "certain":
            continue
        old, new, line = (str(fix.get(k) or "") for k in ("transcribed", "ink", "line"))
        if not old.strip() or not new.strip() or old == new or "\n" in new:
            continue
        word = re.compile(r"(?<!\w)" + re.escape(old) + r"(?!\w)")
        targets = [i for i, l in enumerate(lines) if l.strip() == line.strip()] or [i for i, l in enumerate(lines) if word.search(l)]
        if targets:
            i = targets[0]
            lines[i] = word.sub(lambda _: new, lines[i], count=1)
            applied.append(f"{old} -> {new}")
    return "\n".join(lines), applied


_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*\n?|\n?```\s*$")
_BULLET_RE = re.compile(r"^[ \t]*(?:[•▪◦⁃●]|[-*](?=\s))[ \t]+", re.MULTILINE)
_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
# Printed book-template lines: "----- Active space -----" and footers like "Gynaecology Revision • v4.2 • Marrow 8.0 • 2025"
_TEMPLATE_LINE_RE = re.compile(
    r"^[ \t]*(?:-+[ \t]*Active space[ \t]*-+|[^\n]*•[ \t]*v\d+(?:\.\d+)*[ \t]*•[ \t]*Marrow[^\n]*)[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
# The red "PYQ" tag misread as a non-word (its Y looks like a slash, its Q like O or a). "P/O" is left alone: it is a real ratio.
_PYQ_RE = re.compile(r"(?<![\w/])(?:P/Q|P/a|PY[O0a]|PyQ|PVQ)[ \t]*$", re.MULTILINE)

# Formula notation the model sometimes falls back to: v_i, V_{max}, x^2, \frac{1}{v_i}, "Numerator : / Denominator :".
# Subscripts and superscripts are written as normal characters after their base (Ca²⁺ -> Ca2+, vᵢ -> vi).
_PLAIN_SCRIPTS = str.maketrans(
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵧᵨᵩᵪ" "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ" "ᴬᴮᴰᴱᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾᴿᵀᵁⱽᵂ" "ᵅᵝᵞᵟᵋᶿᵠᵡ",
    "0123456789+-=()aehijklmnoprstuvxβγρφχ" "0123456789+-=()abcdefghijklmnoprstuvwxyz" "ABDEGHIJKLMNOPRTUVW" "αβγδεθφχ",
)
_SCRIPT_RE = re.compile(r"(?<=[\w)\]])([_^])(?:\{([^{}\n]{1,12})\}|([+\-−]?\d+[+\-−]?|[A-Za-z]+|[+\-−]))")
_FRAC_RE = re.compile(r"\\[dt]?frac\{([^{}\n]*)\}\{([^{}\n]*)\}")
_LATEX_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathit|operatorname)\{([^{}\n]*)\}")
_LATEX_SYMBOLS = {r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\geq": "≥", r"\leq": "≤", r"\ge": "≥", r"\le": "≤",
                  r"\rightarrow": "→", r"\to": "→", r"\uparrow": "↑", r"\downarrow": "↓"}
_LATEX_SYMBOL_RE = re.compile("|".join(re.escape(k) + r"(?![A-Za-z])" for k in sorted(_LATEX_SYMBOLS, key=len, reverse=True)))
_MATH_SPAN_RE = re.compile(r"\$\$?([^$\n]*[\\_^{][^$\n]*)\$\$?|\\\((.*?)\\\)")
_NUM_DEN_RE = re.compile(r"^[ \t]*Numerator[ \t]*:[ \t]*(.+?)[ \t]*\n[ \t]*Denominator[ \t]*:[ \t]*(.+?)[ \t]*$", re.MULTILINE | re.IGNORECASE)


def _script(match: "re.Match[str]") -> str:
    body = match.group(2) if match.group(2) is not None else match.group(3)
    return body.replace(" ", "")


def _fraction_part(part: str) -> str:
    part = part.strip()
    if re.search(r"[\s+\-−×·*/]", part) and not (part.startswith("(") and part.endswith(")")):
        return f"({part})"
    return part


def _plain_formulas(text: str) -> str:
    text = _NUM_DEN_RE.sub(lambda m: f"{_fraction_part(m.group(1))}/{_fraction_part(m.group(2))}", text)
    text = text.translate(_PLAIN_SCRIPTS)
    if not re.search(r"[\\_^]", text):
        return text
    text = _MATH_SPAN_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), text)
    text = _LATEX_WRAP_RE.sub(r"\1", text)
    text = _LATEX_SYMBOL_RE.sub(lambda m: _LATEX_SYMBOLS[m.group(0)], text)
    text = _SCRIPT_RE.sub(_script, text)
    previous = None
    while previous != text:  # nested fractions resolve from the inside out
        previous = text
        text = _FRAC_RE.sub(lambda m: f"{_fraction_part(m.group(1))}/{_fraction_part(m.group(2))}", text)
    return text


def clean_output(text: Optional[str]) -> str:
    """Safety net for format rules the model sometimes breaks. Content is never rewritten."""
    if not text:
        return ""
    text = text.strip()
    if text == NO_TEXT_SENTINEL:
        return ""
    text = _FENCE_RE.sub("", text)
    text = _HEADING_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _TEMPLATE_LINE_RE.sub("", text)
    text = text.replace("**", "")
    text = _PYQ_RE.sub("PYQ", text)
    text = _plain_formulas(text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

