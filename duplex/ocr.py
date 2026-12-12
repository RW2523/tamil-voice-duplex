"""Scanned PDFs: pages that are pictures of text, read with Tesseract.

A scanned PDF has no text layer, so `pdftotext` returns nothing and the upload used to be
refused ("a scanned PDF needs OCR first"). Here each empty page is drawn as a grey image
(`pdftoppm`, 200 dpi) and read by Tesseract with the Tamil and English models together.

What to expect (measured on pages of the Tamil Ponniyin Selvan drawn as images, and on an
English page set; `scripts/ocr_check.py` repeats it):

  - Tamil: about 94 words in 100 come out exactly as printed; the rest are mostly one letter
    off (a dot or a vowel sign). Good enough to find and answer from; names may need the
    document's name list corrected by hand.
  - English: 99 in 100.
  - About 2 s a page on one core; pages are read `WORKERS` at a time, so a 300-page scan
    takes about two minutes. It runs inside the upload job, which reports "reading n of N".

Uploads are public: each page is drawn and read in processes of their own, under a ceiling
on memory and time, and at most `MAX_PAGES` pages of a file are read this way.

Tesseract is looked for on the PATH and then in the conda install this machine has
(`DUPLEX_TESSERACT` names another one). Without it, or without its Tamil model, scanned
PDFs are refused with the old message.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

log = logging.getLogger("duplex.ocr")

MAX_PAGES = int(os.getenv("DUPLEX_OCR_PAGES", "300"))     # pages of one file read by OCR
WORKERS = int(os.getenv("DUPLEX_OCR_WORKERS", "6"))       # pages read at a time (of 20 cores)
DPI = 200                     # 300 was no more accurate on book print and half as fast
EMPTY = 10                    # a page with fewer letters than this has no text layer
_CONDA = Path.home() / "miniconda3"


def tesseract() -> tuple[str, dict[str, str]] | None:
    """(the program, the environment it needs), or None if Tamil OCR is not installed."""
    named = os.getenv("DUPLEX_TESSERACT", "")
    for exe in (named, shutil.which("tesseract") or "", str(_CONDA / "bin" / "tesseract")):
        if not exe or not Path(exe).exists():
            continue
        env = dict(os.environ)
        data = Path(exe).resolve().parent.parent / "share" / "tessdata"
        if (data / "tam.traineddata").exists():
            env["TESSDATA_PREFIX"] = str(data)
        try:
            langs = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=10, env=env).stdout.split()
        except (OSError, subprocess.SubprocessError):
            continue
        if "tam" in langs and "eng" in langs:
            return exe, env
    return None


def available() -> bool:
    return bool(shutil.which("pdftoppm")) and tesseract() is not None


def scanned(pages: list[str]) -> list[int]:
    """The pages (0-based) that have no text layer, if the file is a scan: at least one page
    in five is empty. Fewer than that are the blank and picture pages of an ordinary book."""
    empty = [i for i, p in enumerate(pages) if sum(ch.isalnum() for ch in p) < EMPTY]
    return empty if pages and len(empty) * 5 >= len(pages) else []


def _limited(cmd: list[str], cpu: int) -> list[str]:
    limiter = shutil.which("prlimit")
    return ([limiter, f"--as={3 * 1024 ** 3}", f"--cpu={cpu}", "--"] if limiter else []) + cmd


def _page(pdf: Path, number: int, work: Path, exe: str, env: dict[str, str]) -> str:
    """One page (1-based) as text; "" if it cannot be drawn or read."""
    stem = work / f"p{number}"
    try:
        subprocess.run(_limited(["pdftoppm", "-r", str(DPI), "-gray", "-png", "-singlefile",
                                 "-f", str(number), "-l", str(number), str(pdf), str(stem)], 30),
                       capture_output=True, timeout=60, check=True)
        image = stem.with_suffix(".png")
        # One thread per page: the pages are already read side by side.
        done = subprocess.run(_limited([exe, str(image), "stdout", "-l", "tam+eng", "--psm", "3"], 90),
                              capture_output=True, timeout=120, check=True,
                              env={**env, "OMP_THREAD_LIMIT": "1"})
        # Tesseract writes an invisible joiner after a letter that ends in a dot (ம்‌): no text
        # typed or extracted has it, so a word with it would match nothing.
        return done.stdout.decode("utf-8", errors="replace").replace("\u200c", "").replace("\u200d", "")
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("page %d of %s could not be read by OCR: %s", number, pdf.name, exc)
        return ""
    finally:
        stem.with_suffix(".png").unlink(missing_ok=True)


def read(pdf: Path, numbers: list[int], progress: Callable[[str, int, int], None] | None = None) -> dict[int, str]:
    """The text of the given pages (0-based) of a PDF, read by OCR. Raises ValueError when
    there are more pages than may be read this way, or no Tamil OCR on this machine."""
    found = tesseract()
    if not found or not shutil.which("pdftoppm"):
        raise ValueError("no readable text found (a scanned PDF needs OCR first)")
    if len(numbers) > MAX_PAGES:
        raise ValueError(f"this is a scanned PDF of {len(numbers)} pages; at most {MAX_PAGES} can be read")
    exe, env = found
    out: dict[int, str] = {}
    with tempfile.TemporaryDirectory(prefix="duplex-ocr-") as tmp, ThreadPoolExecutor(WORKERS) as pool:
        jobs = {i: pool.submit(_page, pdf, i + 1, Path(tmp), exe, env) for i in numbers}
        for n, (i, job) in enumerate(jobs.items(), 1):
            out[i] = job.result()
            if progress:
                progress("reading", n, len(numbers))
    log.info("%s: %d pages read by OCR, %d characters", pdf.name, len(numbers), sum(len(t) for t in out.values()))
    return out
