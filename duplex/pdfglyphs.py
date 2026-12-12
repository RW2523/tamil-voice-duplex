"""Tamil PDFs whose text layer has lost its letters.

A PDF stores what to draw (numbered glyphs of a font) and, separately, which letters each
glyph stands for. Some producers write that second table only for glyphs that are one
letter: "க" has an entry, the single glyph that draws "தி" or "ம்" has none. Such a file
looks perfect on screen and extracts as rubble — "பொன்னியின் செல்வன்" comes out of
pdftotext as "ெபா ெச வ". Measured on the Project Madurai edition of Ponniyin Selvan
(calibre 2.69, Tamil Sangam MN, 1940 pages): 44% of the Tamil glyphs have no letters, the
vowel signs that are drawn before their consonant (ெ ே ை) stay in front of it, and not
one of the main characters' names survives anywhere in the book.

The glyph numbers are still in the file, so the text can be read exactly, with no OCR:
  1. every glyph is read with its number (pdfminer), and a glyph the PDF gives no letters
     for is looked up in the table of its font below;
  2. a vowel sign drawn before its consonant is put back after it.

Two things keep this from quietly making new rubble:
  - the table is trusted only if the file numbers its glyphs the way the table expects.
    The glyphs the PDF *does* label (க, ச, த …) are in the table too; one disagreement and
    the file is refused;
  - whatever comes out is tested again with damaged(), and refused if it still is.

Tried instead, and left out (2026-12-07, 40 pages spread through the book, scored against
this reader's text, which matches all 299 of the PDF's bookmarks letter for letter):
  - PyMuPDF 1.26 text, falling back to OCR only when a page has no text: the damaged layer
    is not empty, so OCR never ran; 63% of letters wrong, no name recovered. On a sound
    Tamil PDF made by LibreOffice it also dropped the spaces between words (17% of words
    right, where pdftotext had all of them).
  - Tesseract 5.2 (tam, 300 dpi) on pictures of the pages: 3% of letters wrong, 94% of words
    right, 122 of 128 names, 1.8 s a page on one core; its habit is "டூ" for "டு". Good enough
    to be the fallback for scanned PDFs and for fonts with no table here, not good enough to
    replace an exact reading. Called through PyMuPDF it lost the word spaces too.

This file runs on its own as a script (rag.py starts it under resource limits, because
uploads are public and this is a pure-Python PDF parser), so it imports nothing from the
package.

Checked by scripts/pdf_tamil_check.py.
"""
from __future__ import annotations

import re
import sys
import unicodedata

# ----------------------------------------------------------------------------- is it damaged?
_TAMIL = re.compile(r"[஀-௿]")
_CONSONANT = "க-ஹ"
# A vowel sign, a pulli or the au length mark with no consonant before it.
_ORPHAN = re.compile(rf"(?<![{_CONSONANT}])[ா-்ௗ]")
_PULLI = "்"


def damaged(text: str) -> bool:
    """True where Tamil text has lost letters or has its vowel signs out of place.

    Sound Tamil prose has a pulli in about one letter of eight and no vowel sign standing
    alone. The text of a broken layer has signs with no consonant before them (one letter in
    seven, in the book above) or hardly a pulli at all. Short texts are left alone: a title
    and two names prove nothing."""
    text = unicodedata.normalize("NFC", text)
    letters = len(_TAMIL.findall(text))
    if letters < 200:
        return False
    if len(_ORPHAN.findall(text)) > 0.01 * letters:
        return True
    return letters >= 500 and text.count(_PULLI) < 0.02 * letters


# ----------------------------------------------------------------------------- glyph tables
def _tamil_sangam_mn() -> dict[int, str]:
    """Glyph number -> letters in Tamil Sangam MN (regular and bold are numbered alike).

    The 18 consonants sit in blocks of six from 55: the letter, then its ி ீ ு ூ forms, then
    the letter with a pulli. The Grantha letters follow in blocks of four (letter, ி, ீ,
    pulli), and their ு ூ forms come later. Entries marked "the PDF's own" are glyphs this
    kind of file labels itself; they are here to test the numbering, see _Reader."""
    t = {33: "ா", 38: "ெ", 39: "ே", 40: "ை", 216: "ௗ"}                   # the PDF's own
    for i, v in enumerate("அஆஇஈஉஊஎஏஐஒஓ"):                                  # the PDF's own
        t[42 + i] = v
    for i, c in enumerate("கஙசஞடணதநபமயரலவழளறன"):
        base = 55 + 6 * i
        t[base] = c                                                          # the PDF's own
        for k, sign in enumerate("ிீுூ்", 1):
            t[base + k] = c + sign
    for i, c in enumerate(("ஜ", "ஷ", "ஸ", "ஹ", "க்ஷ")):
        base = 163 + 4 * i
        t[base] = c                              # the PDF's own, except க்ஷ, which is one glyph
        for k, sign in enumerate("ிீ்", 1):
            t[base + k] = c + sign
    t[183] = "ஸ்ரீ"
    # Seen in the book and read off the page; the gaps (224, 230–232) were never drawn there.
    t.update({223: "ஜு", 225: "ஷு", 226: "ஸு", 227: "ஹு", 228: "க்ஷு",
              229: "ஜூ", 233: "ஹூ", 234: "க்ஷூ", 243: "ி"})
    return t


# Keyed by the font's family name: lower case, no subset prefix, no style.
TABLES: dict[str, dict[int, str]] = {"tamilsangammn": _tamil_sangam_mn()}

_STYLE = re.compile(r"[-,_ ]?(bold|italic|oblique|regular|medium|light|semibold|demi)+$")


def family(fontname: str) -> str:
    """"AAAAAD+TamilSangamMN-Bold" -> "tamilsangammn"."""
    name = fontname.split("+")[-1].lower()
    while True:
        cut = _STYLE.sub("", name)
        if cut == name:
            return name
        name = cut


# ----------------------------------------------------------------------------- letters in order
_PREFIX = ("ெ", "ே", "ை")                        # drawn before the consonant they follow
_BASE = re.compile(rf"^[{_CONSONANT}]$|^க்ஷ$")     # what such a sign can belong to
# "ௌ" followed by another sign cannot be said. The page shows ெ + letter + ள-shape + sign,
# i.e. the source typed the au sign where it meant ெ … ள ("தௌிவு" for "தெளிவு").
_AU_TYPO = re.compile(rf"([{_CONSONANT}])ௌ([ா-்])")


def logical(tokens: list[str]) -> str:
    """One line of glyphs, in the order they are drawn, as text in the order it is read."""
    out: list[str] = []
    held = ""
    for t in tokens:
        if t in _PREFIX:
            out.append(held)                     # two in a row: a typo in the source, kept as typed
            held = t
        elif held:
            out.append(t + held if _BASE.match(t) else held + t)
            held = ""
        else:
            out.append(t)
    out.append(held)
    # NFC joins what is now adjacent: ெ + ா -> ொ, ே + ா -> ோ, ெ + ௗ -> ௌ.
    text = unicodedata.normalize("NFC", "".join(out))
    text = _AU_TYPO.sub(r"\1ெள\2", text)
    return re.sub(r"[ \t ]+", " ", text).strip()


# ----------------------------------------------------------------------------- paragraphs
def _line_pitch(pages: list[list[tuple[str, float, float, int]]]) -> dict[float, float]:
    """Type size -> the distance from one line to the next inside a paragraph of that size.

    pdfminer groups lines into paragraphs by comparing the gap with the height of the type,
    which fails for widely leaded text: in the book above every line came back as its own
    paragraph. The document says it better itself: among the distances between successive
    lines of one size, the smallest common one is the line pitch and anything clearly larger
    is a paragraph break. "Smallest common", not "most common": in pages of dialogue most
    lines are paragraphs of their own."""
    seen: dict[float, dict[float, int]] = {}
    for lines in pages:
        for (_, size, y, _), (_, size2, y2, _) in zip(lines, lines[1:]):
            step = round((y - y2) * 2) / 2
            if size and size == size2 and 0.8 * size <= step <= 4 * size:
                seen.setdefault(size, {}).setdefault(step, 0)
                seen[size][step] += 1
    pitch = {}
    for size, steps in seen.items():
        total = sum(steps.values())
        common = [s for s, k in steps.items() if k >= max(3, 0.1 * total)]
        if common:
            pitch[size] = min(common)
    return pitch


def _paragraphs(lines: list[tuple[str, float, float, int]], pitch: dict[float, float]) -> str:
    """One page: lines of a paragraph on successive lines, a blank line between paragraphs."""
    out: list[str] = []
    for i, (text, size, y, box) in enumerate(lines):
        if i:
            _, size0, y0, box0 = lines[i - 1]
            if size in pitch:
                same = size == size0 and 0 < y0 - y <= 1.25 * pitch[size]
            else:                                # a size too rare to measure: pdfminer's grouping
                same = box == box0
            out.append("\n" if same else "\n\n")
        out.append(text)
    return "".join(out)


# ----------------------------------------------------------------------------- reading the PDF
class GlyphError(ValueError):
    """The text of this PDF cannot be recovered; the message says why, for the uploader."""


UNKNOWN = "�"
MAX_UNKNOWN = 0.001          # of all glyphs: a stray symbol is tolerated, missing letters are not


def read_pdf(path: str, last_page: int = 0) -> str:
    """The text of a PDF, glyph by glyph. Pages are separated by form feeds, paragraphs by a
    blank line, as pdftotext writes them. Raises GlyphError where the text cannot be trusted."""
    from pdfminer.converter import PDFPageAggregator
    from pdfminer.layout import LAParams, LTAnno, LTChar, LTTextBox, LTTextLine
    from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
    from pdfminer.pdfpage import PDFPage

    class Numbered(PDFPageAggregator):
        """pdfminer forgets a glyph's number once it has its letters; keep it."""

        def render_char(self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate):
            adv = super().render_char(matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate)
            objs = self.cur_item._objs
            if objs and isinstance(objs[-1], LTChar):
                objs[-1].cid = cid
                objs[-1].pt = round(fontsize * (abs(matrix[3]) or abs(matrix[0]) or 1.0), 1)
            return adv

    resources = PDFResourceManager()
    device = Numbered(resources, laparams=LAParams())
    interpreter = PDFPageInterpreter(resources, device)
    glyphs = unknown = 0
    disagree: dict[str, tuple[int, str, str]] = {}
    missing: dict[str, set[int]] = {}

    def letters(c) -> tuple[str, bool]:
        """(letters of one glyph, whether its font is one whose glyphs are in drawn order)"""
        nonlocal glyphs, unknown
        glyphs += 1
        fam = family(c.fontname)
        table = TABLES.get(fam)
        cid = getattr(c, "cid", None)
        text = c.get_text()
        labelled = not (text.startswith("(cid:") and text.endswith(")"))
        if table is None:
            if labelled:
                return text, False
        elif cid in table:
            if labelled and unicodedata.normalize("NFC", text) != table[cid] and text.strip():
                disagree.setdefault(fam, (cid, text, table[cid]))
            return table[cid], True
        elif labelled:
            return text, True
        unknown += 1
        missing.setdefault(fam, set()).add(-1 if cid is None else cid)
        return UNKNOWN, table is not None

    # (letters, type size, height of the line's foot on the page, pdfminer's box) per line, per page
    pages: list[list[tuple[str, float, float, int]]] = []
    with open(path, "rb") as f:
        for n, page in enumerate(PDFPage.get_pages(f)):
            if last_page and n >= last_page:
                break
            interpreter.process_page(page)
            lines: list[tuple[str, float, float, int]] = []
            for b, box in enumerate(device.get_result()):
                if not isinstance(box, LTTextBox):
                    continue
                for line in box:
                    if not isinstance(line, LTTextLine):
                        continue
                    tokens, drawn_order, sizes = [], False, {}
                    for c in line:
                        if isinstance(c, LTChar):
                            text, drawn = letters(c)
                            tokens.append(text)
                            drawn_order = drawn_order or drawn
                            pt = getattr(c, "pt", 0.0)
                            sizes[pt] = sizes.get(pt, 0) + 1
                        elif isinstance(c, LTAnno):
                            tokens.append(" ")
                    text = logical(tokens) if drawn_order else re.sub(r"[ \t\u00a0]+", " ", "".join(tokens)).strip()
                    if text:
                        lines.append((text, max(sizes, key=sizes.get) if sizes else 0.0, line.y0, b))
            pages.append(lines)

    if disagree:
        fam, (cid, has, want) = next(iter(disagree.items()))
        raise GlyphError(f"the font {fam} is numbered differently in this PDF (glyph {cid} is {has!r}, expected {want!r})")
    if unknown > MAX_UNKNOWN * max(glyphs, 1):
        fam, cids = max(missing.items(), key=lambda kv: len(kv[1]))
        raise GlyphError(f"{unknown} of {glyphs} glyphs have no letters (font {fam}, {len(cids)} different glyphs)")
    text = "\f".join(_paragraphs(lines, _line_pitch(pages)) for lines in pages)
    if damaged(text):
        raise GlyphError("the text is still out of order after repair")
    return text


# ----------------------------------------------------------------------------- bookmarks
MAX_BOOKMARKS = 5000


def outline(path: str) -> list[tuple[int, str, int]]:
    """The PDF's bookmarks as (level from 0, title, page from 1), in the order the file lists
    them; [] where it has none. Bookmarks are stored as plain text, apart from the pages, so
    they are right even where the text layer is not — and they say where each part and chapter
    begins without anything being guessed from the look of a line.

    Read here, in the process that runs under limits, for the same reason as the text."""
    from pdfminer.pdfdocument import PDFDocument, PDFNoOutlines
    from pdfminer.pdfpage import PDFPage
    from pdfminer.pdfparser import PDFParser
    from pdfminer.pdftypes import PDFObjRef, resolve1
    from pdfminer.psparser import PSLiteral

    out: list[tuple[int, str, int]] = []
    with open(path, "rb") as f:
        doc = PDFDocument(PDFParser(f))
        number = {page.pageid: n for n, page in enumerate(PDFPage.create_pages(doc), 1)}

        def page_of(dest, depth: int = 0) -> int:
            if depth > 6:
                return 0
            if isinstance(dest, PDFObjRef) and dest.objid in number:
                return number[dest.objid]
            dest = resolve1(dest)
            if isinstance(dest, PSLiteral):
                dest = dest.name
            if isinstance(dest, (bytes, str)):                  # a named destination
                try:
                    return page_of(doc.get_dest(dest), depth + 1)
                except Exception:
                    return 0
            if isinstance(dest, dict):                          # an action, or a destination dictionary
                return page_of(dest.get("D"), depth + 1)
            if isinstance(dest, list) and dest:
                first = dest[0]
                if isinstance(first, PDFObjRef):
                    return number.get(first.objid, 0)
                if isinstance(first, int) and 0 <= first < len(number):
                    return first + 1
            return 0

        try:
            levels = []
            for level, title, dest, action, _ in doc.get_outlines():
                if len(out) >= MAX_BOOKMARKS:
                    break
                page = page_of(dest) if dest is not None else page_of(action)
                title = " ".join(str(title or "").split())
                if page and title:
                    levels.append(level)
                    out.append((level, unicodedata.normalize("NFC", title), page))
        except PDFNoOutlines:
            return []
    low = min(levels, default=0)
    return [(level - low, title, page) for level, title, page in out]


def main(argv: list[str]) -> int:
    """pdfglyphs.py in.pdf out.txt [last page]   — 0: written, 3: cannot be recovered (reason on stderr)
    pdfglyphs.py --outline in.pdf out.json    — the bookmarks, as [[level, title, page], …]"""
    if len(argv) < 3:
        print(main.__doc__, file=sys.stderr)
        return 2
    if argv[1] == "--outline":
        import json
        try:
            marks = outline(argv[2])
        except Exception as exc:                 # no bookmarks is an ordinary PDF, not a failure
            print(f"bookmarks unreadable: {exc}", file=sys.stderr)
            marks = []
        with open(argv[3], "w", encoding="utf-8") as f:
            json.dump(marks, f, ensure_ascii=False)
        return 0
    try:
        text = read_pdf(argv[1], int(argv[3]) if len(argv) > 3 else 0)
    except GlyphError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    with open(argv[2], "w", encoding="utf-8") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
