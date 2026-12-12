"""A PDF with bookmarks, indexed as the book it is.

chunk_text() in rag.py knows nothing about a document but its lines: a short line without
a full stop is taken for a heading, and whatever stands between two blank lines is a
paragraph. On a book that is wrong in ways that add up. Measured on the Tamil Ponniyin
Selvan (1940 pages, 293 chapters, read correctly by pdfglyphs.py):

  - 3,772 different "headings", and only 36% of the passages under a real chapter title;
  - the running header and the page number of every page in the text;
  - 507 paragraphs cut in two by a page break;
  - 26 passages that are nothing but the contents pages;
  - 15% of the passages under 150 characters (single lines of dialogue).

The PDF says what its structure is: its bookmarks give the title and the page of every part
and chapter, as plain text. So, for a PDF that has them:

  1. the header and the page number are taken off every page (recognised by standing in the
     same place page after page, or by being a bookmark's title — not by their look);
  2. the text is cut into sections at the bookmarks, each with the titles above it;
  3. contents pages are left out and written again from the bookmarks, where they are exact;
  4. a paragraph that runs over a page break is put back together;
  5. passages are made of whole paragraphs, never across a section, and each carries the
     titles of its section, its page and its place in the document;
  6. a book over the size one document may have is stored as several, one per top-level
     bookmark (the five parts of the novel).

On that book this gives 7,684 passages at the default size, every one under its chapter's
title, 2% of them under 150 characters. The sizes tried (target/limit in characters ->
passages, typical length, share that names none of 24 main characters):

    420/700   10,790   359   36%        800/1200   5,755   695   20%
    600/900    7,684   515   27%       1100/1600   4,144   968   13%

A passage that only says "he" or "she" cannot be found by a question that uses the name, so
larger is better there; larger is also slower to read and coarser to rank. 600/900 is the
starting point until the sizes have been compared on questions.

Nothing here reads a file: it works on the pages and bookmarks rag.py hands it.
Checked by scripts/book_check.py.
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

Mark = tuple[int, str, int]                       # level from 0, title, page from 1
PART_SEP = " · "                                  # between the titles of a heading, and in a part's name

_QUOTES = str.maketrans("“”‘’", "\"\"''")
_END = re.compile(r"[.!?…।:][\"'”’)\]]*$")        # how a finished paragraph ends
_SENT = re.compile(r"(?<=[.!?।][\"'”’])\s+|(?<=[.!?।])\s+")
_ENTITY = re.compile(r"&(#\d{2,6}|#x[0-9a-fA-F]{2,5}|quot|amp|lt|gt|nbsp|[lr][sd]quo|hellip|[nm]dash);")
_TAG = re.compile(r"</?(div|pre|hr|p|span|br|blockquote|center|font|i|b|em)\b[^<>]{0,60}>", re.I)
_NUMBER = re.compile(r"[-–— ]*\d{1,5}[-–— ]*|[ivxlcdm]{1,7}", re.I)


def flat(text: str) -> str:
    """For comparing: one Unicode form, one kind of quote, single spaces."""
    return " ".join(unicodedata.normalize("NFC", text).translate(_QUOTES).split())


def clean(text: str) -> str:
    """One paragraph as it is stored: the debris of a web page some e-texts carry
    ("நமசிவாயவே!&#8221; </div>") taken out, single spaces."""
    text = _ENTITY.sub(lambda m: html.unescape(m.group(0)), text)
    text = _TAG.sub(" ", text)
    return " ".join(unicodedata.normalize("NFC", text).split())


@dataclass
class Section:
    path: tuple[str, ...]                         # the titles above this text, outermost first
    page: int                                     # where it begins
    paragraphs: list[tuple[int, str]] = field(default_factory=list)       # (page, text)
    listing: bool = False                         # a contents list written from the bookmarks

    @property
    def size(self) -> int:
        return sum(len(t) for _, t in self.paragraphs)


@dataclass
class Passage:
    heading: str
    text: str
    page: int
    seq: int = 0                                  # its place in its document, from 0


@dataclass
class Book:
    sections: list[Section]
    report: dict                                  # what was found and removed, for the log and the checks


def usable(marks: list[Mark], pages: int) -> bool:
    """Bookmarks worth building on: at least three, on at least three pages of the file."""
    return len({p for _, _, p in marks if 1 <= p <= pages}) >= 3


# ----------------------------------------------------------------------------- pages -> sections
def _blocks(page: str) -> list[list[str]]:
    out = []
    for block in re.split(r"\n\s*\n", page):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if lines:
            out.append(lines)
    return out


def _furniture(pages: list[list[list[str]]], titles: set[str]) -> dict:
    """Takes the page number and the running header or footer off every page, in place.

    Each is looked for at the top and at the bottom, and only removed if it stands there on
    at least half the pages: one stray number at the foot of a page is text. A header is a
    single short line that is a bookmark's title or that opens (closes) three pages or more."""
    filled = [p for p in pages if p]
    found = {"page_numbers": 0, "headers": 0, "footers": 0}
    if len(filled) < 4:
        return found

    def single(page, at):
        return flat(page[at][0]) if page and len(page[at]) == 1 else ""

    for at in (-1, 0):                                           # page numbers: foot, then head
        hits = [p for p in filled if _NUMBER.fullmatch(single(p, at))]
        if len(hits) >= 0.5 * len(filled):
            for p in hits:
                del p[at]
            found["page_numbers"] += len(hits)
    for at, name in ((0, "headers"), (-1, "footers")):
        filled = [p for p in pages if p]
        seen = Counter(single(p, at) for p in filled)

        def is_one(p):
            t = single(p, at)
            return bool(t) and len(t) <= 120 and (t in titles or seen[t] >= 3)
        hits = [p for p in filled if is_one(p)]
        if len(hits) >= 0.5 * len(filled):
            for p in hits:
                del p[at]
            found[name] = len(hits)
    return found


def build(pages: list[str], marks: list[Mark]) -> Book:
    """The sections of a PDF, from its pages (as text, paragraphs apart by a blank line) and
    its bookmarks."""
    marks = [(lv, flat(t), p) for lv, t, p in marks if 1 <= p <= len(pages)]
    order = sorted(range(len(marks)), key=lambda i: (marks[i][2], i))
    titles = {t for _, t, _ in marks}
    laid = [_blocks(p) for p in pages]
    report = _furniture(laid, titles)

    # One stream of (page, lines); every bookmark gets the place in it where its text begins.
    stream: list[tuple[int, list[str]]] = [(n, b) for n, blocks in enumerate(laid, 1) for b in blocks]
    first_of_page: dict[int, int] = {}
    for i, (n, _) in enumerate(stream):
        first_of_page.setdefault(n, i)

    def page_start(n: int) -> int:
        while n <= len(pages) and n not in first_of_page:        # an empty page: the next one with text
            n += 1
        return first_of_page.get(n, len(stream))

    heading_at: set[int] = set()
    starts: list[int] = []
    at = 0
    for i in order:
        _, title, page = marks[i]
        begin = max(at, page_start(page))
        end = page_start(page + 1)
        # Its own heading on that page, if the page has it: the text begins after it.
        hit = next((k for k in range(begin, end) if k not in heading_at and flat(" ".join(stream[k][1])) == title), None)
        if hit is not None:
            heading_at.add(hit)
            begin = hit
        starts.append(begin)
        at = begin
    report["headings_found"] = len(heading_at)

    # Titles above each bookmark, by level.
    paths: dict[int, tuple[str, ...]] = {}
    stack: list[tuple[int, str]] = []
    children: dict[int, list[str]] = {}
    open_marks: list[int] = []
    for i, (level, title, _) in enumerate(marks):
        while stack and stack[-1][0] >= level:
            stack.pop()
            open_marks.pop()
        if open_marks:
            children.setdefault(open_marks[-1], []).append(title)
        stack.append((level, title))
        open_marks.append(i)
        paths[i] = tuple(t for _, t in stack)

    def section(path, page, lo, hi) -> Section | None:
        body = [(n, lines) for k, (n, lines) in enumerate(stream[lo:hi], lo) if k not in heading_at]
        if not body:
            return None
        # Lines with letters in them: a contents page also has columns of "1.2.3" and page numbers.
        lines = [ln for ln in (flat(x) for _, block in body for x in block) if re.search(r"[^\W\d_]", ln)]
        if len(lines) >= 3 and sum(ln in titles for ln in lines) >= 0.6 * len(lines):
            report["contents_pages"] = report.get("contents_pages", 0) + len({n for n, _ in body})
            return None                                          # a contents list: written again below
        out = Section(path, page)
        last = 0                                                 # page of the block before this one
        for n, block in body:
            text = clean(" ".join(block))
            if not text:
                continue
            if out.paragraphs and last != n and not _END.search(out.paragraphs[-1][1]):
                p0, t0 = out.paragraphs[-1]                      # ran over the page break
                out.paragraphs[-1] = (p0, t0 + " " + text)
                report["joined_over_pages"] = report.get("joined_over_pages", 0) + 1
            else:
                out.paragraphs.append((n, text))
            last = n
        return out if out.paragraphs else None

    sections: list[Section] = []
    if starts:
        front = section((), 1, 0, starts[0])
        if front:
            sections.append(front)
    for rank, i in enumerate(order):
        lo = starts[rank]
        hi = starts[rank + 1] if rank + 1 < len(order) else len(stream)
        made = section(paths[i], marks[i][2], lo, hi)
        if made:
            sections.append(made)
        if i in children and len(children[i]) >= 3:
            sections.append(_listing(paths[i], marks[i][2], children[i]))
    report["sections"] = len(sections)
    report["bookmarks"] = len(marks)
    return Book(sections, report)


def _listing(path: tuple[str, ...], page: int, titles: list[str], width: int = 560) -> Section:
    """The contents of one part, from the bookmarks: the titles in order, a few hundred
    characters to a paragraph."""
    out = Section(path, page, listing=True)
    line = ""
    for t in titles:
        if line and len(line) + len(t) + 2 > width:
            out.paragraphs.append((page, line))
            line = ""
        line = f"{line}; {t}" if line else t
    if line:
        out.paragraphs.append((page, line))
    return out


# ----------------------------------------------------------------------------- sections -> passages
def language(sections: list[Section]) -> str:
    """"ta" or "en", by the letters of the text (not of the contents lists)."""
    ta = la = 0
    for s in sections:
        if s.listing:
            continue
        for _, t in s.paragraphs[:40]:
            ta += len(re.findall(r"[஀-௿]", t))
            la += len(re.findall(r"[A-Za-z]", t))
    return "ta" if ta >= la else "en"


def contents_label(lang: str) -> str:
    return "பொருளடக்கம்" if lang == "ta" else "Contents"


def passages(sec: Section, target: int, limit: int, label: str = "") -> list[Passage]:
    """Whole paragraphs up to `target` characters. A paragraph over `limit` is cut at the ends
    of sentences; a stub left at the end of the section joins the passage before it."""
    heading = PART_SEP.join(sec.path + ((label,) if sec.listing and label else ()))
    if sec.listing:
        return [Passage(heading, t, n) for n, t in sec.paragraphs]
    out: list[Passage] = []
    buf, at = "", 0

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            out.append(Passage(heading, buf.strip(), at))
        buf = ""

    for page, para in sec.paragraphs:
        if len(para) > limit:
            flush()
            piece, at = "", page
            for sent in _SENT.split(para):
                if piece and len(piece) + len(sent) > target:
                    out.append(Passage(heading, piece.strip(), page))
                    piece = ""
                piece += sent + " "
            buf = piece
            continue
        if buf and len(buf) + len(para) > target:
            flush()
        if not buf:
            at = page
        buf += para + " "
    flush()
    if len(out) > 1 and len(out[-1].text) < target / 3 and len(out[-2].text) + len(out[-1].text) < limit:
        out[-2].text += " " + out[-1].text
        out.pop()
    return out


def documents(book: Book, name: str, target: int, limit: int, max_chars: int) -> list[tuple[str, list[Passage]]]:
    """(document name, its passages in order). One document if the book fits in `max_chars`;
    otherwise one per top-level bookmark, named "<file> · <title>". Front matter and a
    top-level section too small to stand alone (a title page: under 1/400 of what a document
    may hold) go with the part after them."""
    small = max_chars // 400
    label = contents_label(language(book.sections))

    def numbered(secs: list[Section]) -> list[Passage]:
        out = [p for s in secs for p in passages(s, target, limit, label)]
        for i, p in enumerate(out):
            p.seq = i
        return out

    if sum(s.size for s in book.sections) <= max_chars:
        return [(name, numbered(book.sections))]
    groups: list[tuple[str, list[Section]]] = []
    for s in book.sections:
        top = s.path[0] if s.path else ""
        if groups and groups[-1][0] == top:
            groups[-1][1].append(s)
        else:
            groups.append((top, [s]))
    merged: list[tuple[str, list[Section]]] = []
    carry: list[Section] = []
    for top, secs in groups:
        if not top or sum(s.size for s in secs) < small:
            carry += secs
            continue
        merged.append((top, carry + secs))
        carry = []
    if carry:
        if merged:
            merged[-1][1].extend(carry)
        else:
            merged.append(("", carry))
    out = []
    for top, secs in merged:
        size = sum(s.size for s in secs)
        if size > max_chars:
            raise ValueError(f"one part of this PDF is too large to index ({size:,} characters: {top[:60]})")
        out.append((f"{name}{PART_SEP}{top}" if top else name, numbered(secs)))
    return out
