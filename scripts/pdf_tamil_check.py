"""Checks of the reader for Tamil PDFs with a broken text layer (duplex/pdfglyphs.py).

    .venv/bin/python scripts/pdf_tamil_check.py                 the rules, no file needed
    .venv/bin/python scripts/pdf_tamil_check.py book.pdf        and one real PDF, end to end

With a PDF: the text is extracted the way an upload extracts it (pdftotext, then the glyph
reader if the text is damaged), and every bookmark of the PDF must be found, letter for
letter, on the page it points to. Bookmarks are stored as plain text and are not touched by
whatever broke the text layer, so they are an answer key the file brings with it.
"""
from __future__ import annotations

import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duplex.pdfglyphs import TABLES, damaged, family, logical          # noqa: E402

T = TABLES["tamilsangammn"]
fails = 0


def check(name: str, got, want) -> None:
    global fails
    if got != want:
        fails += 1
        print(f"FAIL {name}: got {got!r}, wanted {want!r}")


def glyphs(*ids) -> list[str]:
    return [T[i] if isinstance(i, int) else i for i in ids]


# Glyphs in the order the PDF draws them -> text in the order it is read.
check("letter + pulli + i-form", logical(glyphs(42, 96, 92, 115, 33, 115, 114)), "அத்தியாயம்")
check("ே goes behind its consonant", logical(glyphs(133, 102, 92, 115, 96, 39, 91, 133, 162)), "வந்தியத்தேவன்")
check("ெ + ா becomes ொ", logical(glyphs(38, 103, 33, 162, 158, 116, 162)), "பொன்னியின்")
check("ே + ா becomes ோ", logical(glyphs(39, 55, 33, 116, 132)), "கோயில்")
check("ை goes behind its consonant", logical(glyphs(58, 102, 91, 40, 133)), "குந்தவை")
check("ெ + ௗ becomes ௌ", logical(glyphs(38, 109, 216, 157, 114)), "மௌனம்")
check("ௌ before a sign was meant as ெ…ள", logical(glyphs(38, 91, 216, 243, 136, 114)), "தெளிவும்")
check("க்ஷ takes the sign as one letter", logical(glyphs(39, 179, 96, 92, 121, 114)), "க்ஷேத்திரம்")
check("words stay apart", logical(glyphs(38, 103, 33, 162, 158, 116, 162, "\t", 38, 67, 132, 133, 162)), "பொன்னியின் செல்வன்")
check("a sign before a space is left as typed", logical(glyphs(38, " ", 55)), "ெ க")
check("u-forms", T[58] + T[124] + T[107] + T[94], "குருபூது")
check("grantha", T[164] + T[170] + T[174] + T[178] + T[183], "ஜிஷ்ஸ்ஹ்ஸ்ரீ")

check("family, subset and style removed", family("AAAAAD+TamilSangamMN-Bold"), "tamilsangammn")
check("family, plain", family("Latha"), "latha")

GOOD = ("வந்தியத்தேவன் கொள்ளிடத்தைத் தாண்டி விட்ட பின்னர் அச்சோழ நாட்டின் நீர்வளமும் நிலவளமும் "
        "எப்படியிருக்கும் என்று எண்ணிக் கொண்டே குதிரையைச் செலுத்தினான். ") * 6
BROKEN = ("வ ய ேதவ ெகா ட ைத தா ட ன அ ேசாழ நா ர வள லவள "
          "எ ப எ எ ெகா ேட ைரைய ெச னா . ") * 12
check("sound Tamil", damaged(GOOD), False)
check("letters lost, signs in front", damaged(BROKEN), True)
check("English", damaged("The prince rode south along the lake. " * 40), False)
check("too short to judge", damaged("ெபா ெச வ"), False)
check("sound Tamil with English names", damaged(GOOD + "Vandiyathevan (வந்தியத்தேவன்) rode on. " * 20), False)

rules = 19
print(f"{rules - fails} of {rules} rule checks passed")

if len(sys.argv) > 1:
    from pypdf import PdfReader
    from duplex import rag

    pdf = Path(sys.argv[1])
    rag.MAX_PDF_PAGES = 10 ** 6                       # the whole file, whatever uploads allow
    t0 = time.perf_counter()
    text = rag.extract_text(pdf)
    took = time.perf_counter() - t0
    print(f"{pdf.name}: {len(text):,} characters in {took:.0f} s; damaged after extraction: {damaged(text)}")
    check("extracted text is sound", damaged(text), False)
    check("no glyph left without letters", text.count("�") + text.count("(cid:"), 0)

    from duplex.pdfglyphs import read_pdf
    reader = PdfReader(str(pdf))

    def walk(items):
        for it in items:
            if isinstance(it, list):
                yield from walk(it)
            else:
                yield it.title, reader.get_destination_page_number(it)

    def plainly(s: str) -> str:
        s = unicodedata.normalize("NFC", s).translate(str.maketrans("“”‘’", "\"\"''"))
        return re.sub(r"\s+", " ", s).strip()

    marks = [(plainly(t), p) for t, p in walk(reader.outline) if re.search(r"[஀-௿]", t)]
    if marks:
        pages = [plainly(p) for p in read_pdf(str(pdf)).split("\f")]
        found = [(t, p) for t, p in marks if p < len(pages) and t in pages[p]]
        print(f"bookmarks found letter for letter on their page: {len(found)} of {len(marks)}")
        for t, p in [m for m in marks if m not in found][:8]:
            print(f"   missing on page {p + 1}: {t!r}")
            print(f"      page begins: {pages[p][:120]!r}")
        check("every bookmark is on its page", len(found), len(marks))
    else:
        print("no Tamil bookmarks in this PDF: nothing to compare the text with")

sys.exit(1 if fails else 0)
