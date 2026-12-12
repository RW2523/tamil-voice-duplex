"""Checks of how a PDF with bookmarks is cut into passages (duplex/book.py, and its use in rag.py).

    .venv/bin/python scripts/book_check.py                 the rules, on a small made-up book
    .venv/bin/python scripts/book_check.py book.pdf        and one real PDF, as an upload would index it

No model is loaded: the index is built in a temporary folder with a stand-in for the embedder.
"""
from __future__ import annotations

import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duplex import book, rag                                            # noqa: E402

fails = checks = 0


def check(name: str, got, want) -> None:
    global fails, checks
    checks += 1
    if got != want:
        fails += 1
        print(f"FAIL {name}: got {got!r}, wanted {want!r}")


class NoEmbedder:
    model_id = "none"

    def docs(self, texts, progress=None):
        return np.zeros((len(texts), 4), dtype=np.float32)

    def query(self, text):
        return np.zeros(4, dtype=np.float32)


# ----------------------------------------------------------------------------- a made-up book
def page(header: str, number: int, *blocks: str) -> str:
    return "\n\n".join([header, *blocks, str(number)])


LONG = "இது ஒரு நீண்ட வாக்கியம், இதில் பல சொற்கள் உள்ளன. " * 12                 # one paragraph over any limit
PAGES = [
    page("Contents", 1, "பாகம் ஒன்று\nஅத்தியாயம் 1 - ஆறு\nஅத்தியாயம் 2 - மலை\nஅத்தியாயம் 3 - கடல்", "1\n1.1\n1.2\n1.3"),
    page("பாகம் ஒன்று", 2, "பாகம் ஒன்று", "அத்தியாயம் 1 - ஆறு\nஅத்தியாயம் 2 - மலை\nஅத்தியாயம் 3 - கடல்"),
    page("அத்தியாயம் 1 - ஆறு", 3, "அத்தியாயம் 1 - ஆறு", "ஆற்றின் கரையில் ஒரு வீரன் நின்றான். அவன் பெயர் வந்தியத்தேவன்.",
         "“யார் அங்கே?” என்று கேட்டான்.", "அவன் குதிரையை நோக்கி நடந்து சென்று அதன் முதுகைத் தட்டிக்"),
    page("அத்தியாயம் 1 - ஆறு", 4, "கொடுத்தான். குதிரை கனைத்தது.", "பாட்டின் முதல் வரி இதுவே&#8221; </div>", "42"),
    page("அத்தியாயம் 2 - மலை", 5, "அத்தியாயம் 2 - மலை", LONG.strip()),
    page("அத்தியாயம் 3 - கடல்", 6, "அத்தியாயம் 3 - கடல்", "கடல் அமைதியாக இருந்தது.", "முடிவு."),
    page("பாகம் இரண்டு", 7, "பாகம் இரண்டு", "அத்தியாயம் 1 - காடு\nஅத்தியாயம் 2 - நகரம்\nஅத்தியாயம் 3 - அரண்மனை"),
    page("அத்தியாயம் 1 - காடு", 8, "அத்தியாயம் 1 - காடு", "காட்டில் இருள் சூழ்ந்தது. " * 8),
    page("அத்தியாயம் 2 - நகரம்", 9, "அத்தியாயம் 2 - நகரம்", "நகரத்தில் திருவிழா நடந்தது. " * 8),
    page("அத்தியாயம் 3 - அரண்மனை", 10, "அத்தியாயம் 3 - அரண்மனை", "அரண்மனையில் அரசர் இருந்தார். " * 8),
]
MARKS = [(0, "பாகம் ஒன்று", 2), (1, "அத்தியாயம் 1 - ஆறு", 3), (1, "அத்தியாயம் 2 - மலை", 5), (1, "அத்தியாயம் 3 - கடல்", 6),
         (0, "பாகம் இரண்டு", 7), (1, "அத்தியாயம் 1 - காடு", 8), (1, "அத்தியாயம் 2 - நகரம்", 9), (1, "அத்தியாயம் 3 - அரண்மனை", 10)]

made = book.build(PAGES, MARKS)
r = made.report
check("page numbers taken off every page", r["page_numbers"], 10)
check("headers taken off (the one that stands on a single page is not one)", r["headers"], 9)
check("every bookmark's heading found on its page", r["headings_found"], 8)
check("contents pages left out", r.get("contents_pages"), 3)
check("one paragraph joined over a page break", r.get("joined_over_pages"), 1)
by_path = {s.path + (("list",) if s.listing else ()): s for s in made.sections}
ch1 = by_path[("பாகம் ஒன்று", "அத்தியாயம் 1 - ஆறு")]
texts = [t for _, t in ch1.paragraphs]
check("the paragraph is whole again", texts[2], "அவன் குதிரையை நோக்கி நடந்து சென்று அதன் முதுகைத் தட்டிக் கொடுத்தான். குதிரை கனைத்தது.")
check("web debris cleaned, and a number inside the text kept", texts[3:], ["பாட்டின் முதல் வரி இதுவே”", "42"])
check("the heading is not repeated in the text", any("அத்தியாயம்" in t for t in texts), False)
check("a contents list is written from the bookmarks", [t for _, t in by_path[("பாகம் ஒன்று", "list")].paragraphs],
      ["அத்தியாயம் 1 - ஆறு; அத்தியாயம் 2 - மலை; அத்தியாயம் 3 - கடல்"])
check("language of the text", book.language(made.sections), "ta")

ps = book.passages(by_path[("பாகம் ஒன்று", "அத்தியாயம் 2 - மலை")], 300, 450)
check("a long paragraph is cut at sentence ends", all(p.text.endswith(".") for p in ps), True)
check("and its pieces stay within the target", max(len(p.text) for p in ps) <= 300, True)
check("nothing is lost in the cutting", " ".join(p.text for p in ps), LONG.strip())
check("heading carries part and chapter", ps[0].heading, "பாகம் ஒன்று · அத்தியாயம் 2 - மலை")
ps = book.passages(by_path[("பாகம் ஒன்று", "அத்தியாயம் 3 - கடல்")], 600, 900)
check("a stub joins the passage before it", [p.text for p in ps], ["கடல் அமைதியாக இருந்தது. முடிவு."])

one = book.documents(made, "b.pdf", 600, 900, max_chars=10 ** 6)
check("a book that fits is one document", [n for n, _ in one], ["b.pdf"])
check("passages are numbered in order", [p.seq for p in one[0][1]], list(range(len(one[0][1]))))
two = book.documents(made, "b.pdf", 600, 900, max_chars=1000)
check("a book that does not fit is one document per part", [n for n, _ in two], ["b.pdf · பாகம் ஒன்று", "b.pdf · பாகம் இரண்டு"])
check("no passage is in two parts", sum(len(p) for _, p in two), len(one[0][1]))
check("each part is numbered from 0", [ps[0].seq for _, ps in two], [0, 0])
check("no bookmarks to build on", book.usable(MARKS[:2], 10), False)
check("bookmarks beyond the pages read do not count", book.usable([(0, "a", 50), (0, "b", 60), (0, "c", 70)], 10), False)

# In the index: a book stored as parts is replaced as a whole.
kb = rag.KnowledgeBase(Path(tempfile.mkdtemp(prefix="book_check_")), NoEmbedder())
saved = rag.MAX_CHARS
rag.MAX_CHARS = 1000
first = kb._add_book("b.pdf", made)
kb.add_text("other.txt", "This file has nothing to do with the book. " * 5)
again = kb._add_book("b.pdf", made)
rag.MAX_CHARS = saved
names = Counter(c.doc for c in kb.chunks)
check("stored as two documents", [d["name"] for d in first], ["b.pdf · பாகம் ஒன்று", "b.pdf · பாகம் இரண்டு"])
check("uploading again replaces every part", sum(v for k, v in names.items() if k.startswith("b.pdf")), sum(d["passages"] for d in again))
check("and leaves other files alone", names["other.txt"] > 0, True)
kb.add_text("b.pdf", "The same name, now a plain file. " * 5)
check("a plain file of that name replaces the parts too", sorted(k for k in Counter(c.doc for c in kb.chunks)), ["b.pdf", "other.txt"])
check("page and place are stored", all(c.page > 0 for c in rag.KnowledgeBase(kb.root, NoEmbedder()).chunks if c.doc != "b.pdf" and c.doc != "other.txt"), True)

print(f"{checks - fails} of {checks} rule checks passed")

# ----------------------------------------------------------------------------- a real PDF
if len(sys.argv) > 1:
    pdf = Path(sys.argv[1])
    t0 = time.perf_counter()
    pages, marks = rag.extract_pdf(pdf)
    t1 = time.perf_counter()
    print(f"\n{pdf.name}: {len(pages)} pages, {len(marks)} bookmarks, read in {t1 - t0:.0f} s")
    if not book.usable(marks, len(pages)):
        print("no bookmarks to build on: this PDF goes to the paragraph chunker")
        sys.exit(1 if fails else 0)
    made = book.build(pages, marks)
    print("   " + ", ".join(f"{k} {v}" for k, v in made.report.items()))
    kb = rag.KnowledgeBase(Path(tempfile.mkdtemp(prefix="book_check_")), NoEmbedder())
    kb.book_chunks = "all"
    out = kb.add_documents(pdf, pdf.name)
    print(f"   indexed in {time.perf_counter() - t1:.0f} s (no embedding) as {len(out)} document(s):")
    for d in out:
        print(f"      {d['name']}: {d['passages']} passages, {d['language']}")
    cs = kb.chunks
    L = sorted(len(c.text) for c in cs)
    titles = {book.flat(t) for _, t, _ in marks}
    print(f"   passages {len(cs):,}; characters 10/50/90th {L[len(L) // 10]}/{L[len(L) // 2]}/{L[9 * len(L) // 10]}, longest {L[-1]}; under 150: {100 * sum(x < 150 for x in L) / len(L):.1f}%")
    check("every passage is under a bookmark's title", sum(1 for c in cs if c.heading.split(book.PART_SEP)[-1] not in titles
                                                           and c.heading.split(book.PART_SEP)[-1] not in ("பொருளடக்கம்", "Contents")), 0)
    check("no passage is only a page number", sum(1 for c in cs if re.fullmatch(r"[\d\s]{1,8}", c.text)), 0)
    check("no web debris left", sum(1 for c in cs if re.search(r"&#\d+;|</?div|</?pre|</hr>", c.text)), 0)
    check("no passage repeats its own heading as text", sum(1 for c in cs if book.flat(c.text) in titles), 0)
    check("passages of each document are numbered in order",
          all([c.seq for c in cs if c.doc == d["name"]] == list(range(d["passages"])) for d in out), True)
    check("pages never go backwards inside a document",
          all(a.page <= b.page for a, b in zip(cs, cs[1:]) if a.doc == b.doc), True)
    over = [c for c in cs if len(c.text) > kb.book_limit]
    print(f"   passages over the limit of {kb.book_limit}: {len(over)} (single sentences longer than it)")
    i = next(k for k, c in enumerate(cs) if "12 - " in c.heading)
    for c in cs[i:i + 2]:
        print(f"   [{c.doc} | {c.heading} | page {c.page} | no. {c.seq}]\n      {c.text[:300]}")
    print(f"{checks - fails} of {checks} checks passed")

sys.exit(1 if fails else 0)
