"""Scanned PDFs are read by OCR (duplex/ocr.py). No models needed.

Each test PDF is turned into a scan (its pages drawn as images and put back into a PDF with
no text layer), read the way an upload reads it, and compared word for word with the text
of the original.

    .venv/bin/python scripts/ocr_check.py                 # the handbook (Tamil) and the manual (English)
    .venv/bin/python scripts/ocr_check.py book.pdf 20 31  # pages 20 to 31 of another PDF
"""
from __future__ import annotations

import difflib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from duplex import ocr, rag  # noqa: E402

WORD = re.compile(r"[\w஀-௿]+")


def as_scan(pdf: Path, first: int, last: int, out: Path) -> None:
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", "150", "-gray", "-png", "-f", str(first), "-l", str(last), str(pdf), f"{tmp}/p"], check=True)
        images = [Image.open(f).convert("L") for f in sorted(Path(tmp).glob("p*.png"))]
        images[0].save(out, save_all=True, append_images=images[1:], resolution=150)


def check(pdf: Path, first: int, last: int, floor: float) -> bool:
    truth = "\n".join(rag._pdf_pages(pdf, last)[first - 1:])
    with tempfile.TemporaryDirectory() as tmp:
        scan = Path(tmp) / "scan.pdf"
        as_scan(pdf, first, last, scan)
        count = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(scan)], capture_output=True, text=True).stdout).group(1))
        t = time.time()
        steps: list[tuple] = []
        report: dict = {}
        pages, _ = rag.extract_pdf(scan, lambda *a: steps.append(a), report)
        took = time.time() - t
    want, got = WORD.findall(truth), WORD.findall("\n".join(pages))
    same = sum(b.size for b in difflib.SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks())
    share = same / max(1, len(want))
    clean = not any(ch in "\u200c\u200d" for p in pages for ch in p)        # no invisible joiners left in
    ok = share >= floor and report.get("ocr_pages") == count and len(steps) == count and clean
    print(f"{'ok  ' if ok else 'FAIL'} {pdf.name}: {report.get('ocr_pages')} of {count} pages read by OCR, "
          f"{same} of {len(want)} words exact ({share:.1%}, floor {floor:.0%}), {took:.1f} s, {len(steps)} progress reports")
    return ok


def main() -> int:
    if not ocr.available():
        print("FAIL Tesseract with the Tamil model, or pdftoppm, is not installed: scanned PDFs are refused")
        return 1
    if len(sys.argv) > 1:
        pdf = Path(sys.argv[1])
        first, last = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1, 10)
        return 0 if check(pdf, first, last, 0.85) else 1
    formats = ROOT / "data" / "rag_eval" / "formats"
    good = [check(formats / "aruvi_handbook_ta.pdf", 1, 99, 0.85), check(formats / "nila_manual_en.pdf", 1, 99, 0.95)]
    # A text PDF must not be taken for a scan.
    plain: dict = {}
    rag.extract_pdf(formats / "nila_manual_en.pdf", None, plain)
    print(f"{'ok  ' if not plain else 'FAIL'} a PDF with a text layer is not sent to OCR")
    return 0 if all(good) and not plain else 1


if __name__ == "__main__":
    sys.exit(main())
