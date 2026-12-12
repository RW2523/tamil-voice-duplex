"""Knowledge base for the voice agent: files in Tamil or English, one shared index.

Design (after EchoMind's hybrid RAG: embeddings plus keyword evidence):

  ingest   file -> text -> short passages -> multilingual embedding -> store
  search   question -> (a) vector search: meaning, works ACROSS languages, so a Tamil
                        question finds an English passage
                       (b) keyword overlap on character n-grams, as a small bonus
                        within the question's own language: exact names, numbers,
                        codes; robust to Tamil suffixes and small ASR slips
                    -> top passages

No translation anywhere on the question path. The store is a folder: passages in
chunks.jsonl, vectors in vectors.npy, both rewritten atomically on every change.
"""
from __future__ import annotations

import json
import os
import logging
import math
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import book, gpu, ocr
from .echo_guard import words
from .ligatures import looks_damaged
from .ligatures import repair as repair_ligatures
from .pdfglyphs import damaged as tamil_damaged

log = logging.getLogger("duplex.rag")

TAMIL = re.compile(r"[஀-௿]")
LATIN = re.compile(r"[A-Za-z]")
MAX_PDF_PAGES = 500
MAX_CHARS = 2_000_000          # per document, after extraction
# A PDF with bookmarks is indexed as a book (book.py) and may be longer: it is stored as one
# document per part, each within MAX_CHARS. Extraction keeps its ceilings on time and memory.
MAX_BOOK_PAGES = 3000
MAX_BOOK_CHARS = 8_000_000     # the whole book
SENT_END = re.compile(r"(?<=[.!?।])\s+")


# ----------------------------------------------------------------------------- text in
MAX_DOCX_BYTES = 100 * 1024 * 1024      # a .docx is a zip: what it may unpack to
MAX_PDF_TEXT = 64 * 1024 * 1024         # what pdftotext may write


def write_atomic(path: Path, text: str) -> None:
    """Replace a file in one step, so a crash or power cut mid-write leaves the old one whole."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default):
    """The JSON in `path`, or `default` if it is missing or unreadable. A damaged file is set
    aside (name + ".damaged") instead of stopping the server from starting."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        log.error("%s is unreadable (%s); set aside as %s.damaged and starting without it", path, exc, path.name)
        try:
            os.replace(path, path.with_name(path.name + ".damaged"))
        except OSError:
            pass
        return default


# ----------------------------------------------------------------------------- text in
def extract_text(path: Path) -> str:
    """Plain text from a PDF, Word or text file. A scanned PDF is read by OCR where that is
    installed (ocr.py); otherwise it comes back (nearly) empty and the caller rejects it."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "\n\n".join(extract_pdf(path)[0][:MAX_PDF_PAGES])
    if suffix == ".docx":
        import zipfile
        try:
            with zipfile.ZipFile(path) as z:
                unpacked = sum(i.file_size for i in z.infolist())
        except zipfile.BadZipFile:
            raise ValueError("not a readable Word file") from None
        if unpacked > MAX_DOCX_BYTES:               # a few kilobytes can unpack to gigabytes
            raise ValueError("this Word file is too large to read")
        from docx import Document
        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n\n".join(parts)
    if suffix in (".txt", ".md"):
        raw = path.read_bytes()
        for enc in ("utf-8-sig", "utf-16"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")
    raise ValueError(f"unsupported file type: {suffix}")


def extract_pdf(path: Path, progress: "Progress | None" = None,
                report: dict | None = None) -> tuple[list[str], list[tuple[int, str, int]]]:
    """(the pages of a PDF as text, its bookmarks). With bookmarks to build on, the file is
    read to MAX_BOOK_PAGES; without, to MAX_PDF_PAGES as before. Pages of a scanned PDF,
    which have no text layer, are read by OCR (ocr.py)."""
    marks = _pdf_outline(path)
    last = MAX_BOOK_PAGES if len({p for _, _, p in marks}) >= 3 else MAX_PDF_PAGES
    pages = _pdf_pages(path, last)
    # (pdftotext ends its output with a page break: the last piece is not a page.)
    empty = ocr.scanned(pages[:-1] if len(pages) > 1 and not pages[-1].strip() else pages)
    if empty and ocr.available():
        for i, text in ocr.read(path, empty, progress).items():
            pages[i] = text
        if report is not None:
            report["ocr_pages"] = len(empty)
    return pages, marks


def _limited(cmd: list[str], cpu: int) -> list[str]:
    limiter = shutil.which("prlimit")
    if not limiter:
        return cmd
    return [limiter, f"--as={4 * 1024 ** 3}", f"--fsize={MAX_PDF_TEXT}", f"--cpu={cpu}", "--"] + cmd


def _pdf_outline(path: Path) -> list[tuple[int, str, int]]:
    """The bookmarks of a PDF as (level, title, page), [] if it has none or they cannot be
    read. Read by pdfglyphs.py in a process of its own, under the ceilings the text gets."""
    out = path.with_name(path.name + ".outline.json")
    cmd = _limited([sys.executable, "-I", str(Path(__file__).with_name("pdfglyphs.py")), "--outline", str(path), str(out)], 60)
    try:
        subprocess.run(cmd, capture_output=True, timeout=60, check=True)
        marks = json.loads(out.read_text(encoding="utf-8"))
        return [(int(lv), str(t), int(p)) for lv, t, p in marks]
    except (subprocess.SubprocessError, OSError, ValueError, TypeError) as exc:
        log.warning("bookmarks of %s could not be read: %s", path.name, exc)
        return []
    finally:
        out.unlink(missing_ok=True)


def _pdf_pages(path: Path, last: int) -> list[str]:
    """The first `last` pages of a PDF, one text each.

    Poppler's pdftotext first: it decodes Tamil text layers correctly, where pypdf
    scrambles them (about a quarter of the characters wrong on a LibreOffice-made
    Tamil PDF). pypdf is used only where poppler is not installed.

    Uploads are public, so pdftotext runs with a ceiling on its memory, its time and the
    size of what it writes, and a PDF it cannot get through is refused rather than handed
    to a second parser with no limits."""
    exe = shutil.which("pdftotext")
    if not exe:
        from pypdf import PdfReader
        pages = PdfReader(str(path)).pages
        return [(page.extract_text() or "") for page in pages[:last]]
    out = path.with_name(path.name + ".txt")
    cmd = _limited([exe, "-layout", "-enc", "UTF-8", "-l", str(last), str(path), str(out)], 120)
    try:
        subprocess.run(cmd, capture_output=True, timeout=120, check=True)
        with open(out, "rb") as f:
            raw = f.read(MAX_PDF_TEXT)
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("pdftotext could not read %s: %s", path.name, exc)
        raise ValueError("this PDF could not be read") from None
    finally:
        out.unlink(missing_ok=True)
    # -layout pads with spaces to keep columns; chunking collapses them and keeps paragraph breaks.
    text = raw.decode("utf-8", errors="replace")
    if tamil_damaged(text):
        # The text layer has lost letters (see pdfglyphs.py): read it glyph by glyph, or
        # refuse it. Indexing it as it is would look like a successful upload of a file
        # that no question can ever find anything in.
        text = _glyph_text(path, last)
    return text.split("\f")


def _glyph_text(path: Path, last: int) -> str:
    """A Tamil PDF with a broken text layer, read by pdfglyphs.py in a process of its own:
    it is a PDF parser written in Python, given the same ceilings as pdftotext above (a
    1940-page book takes it 80 s and 0.4 GB)."""
    out = path.with_name(path.name + ".glyphs.txt")
    cmd = _limited([sys.executable, "-I", str(Path(__file__).with_name("pdfglyphs.py")), str(path), str(out), str(last)], 300)
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=300)
        if done.returncode == 3:                 # read, and judged beyond repair: say why
            reason = done.stderr.decode("utf-8", errors="replace").strip()[:200]
            log.warning("text layer of %s cannot be repaired: %s", path.name, reason)
            raise ValueError(f"the Tamil text in this PDF is damaged and could not be repaired ({reason})")
        done.check_returncode()
        with open(out, "rb") as f:
            raw = f.read(MAX_PDF_TEXT)
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("glyph reader could not read %s: %s", path.name, exc)
        raise ValueError("the Tamil text in this PDF is damaged and could not be repaired") from None
    finally:
        out.unlink(missing_ok=True)
    log.info("text layer of %s was damaged; read glyph by glyph", path.name)
    return raw.decode("utf-8", errors="replace")


def language_of(text: str) -> str:
    ta, la = len(TAMIL.findall(text)), len(LATIN.findall(text))
    return "ta" if ta >= la else "en"


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r", "")
    text = re.sub(r"[ \t ]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _is_heading(block: str) -> bool:
    return "\n" not in block and len(block) <= 70 and block[-1:] not in ".!?:।,;"


def chunk_text(text: str, target: int = 420, limit: int = 700) -> list[tuple[str, str]]:
    """(heading, passage) pairs of a few sentences each. A short line with no end
    punctuation is a heading and stays attached to what follows it."""
    blocks: list[str] = []
    for para in _clean(text).split("\n\n"):
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        # "Heading\nBody…" inside one paragraph: split the heading off.
        if len(lines) > 1 and _is_heading(lines[0]):
            blocks.append(lines[0])
            lines = lines[1:]
        blocks.append(" ".join(lines))

    out: list[tuple[str, str]] = []
    heading, buf = "", ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            out.append((heading, buf.strip()))
        buf = ""

    for block in blocks:
        if _is_heading(block):
            flush()
            heading = block
            continue
        if len(block) > limit:                               # long paragraph: cut at sentences
            flush()
            piece = ""
            for sent in SENT_END.split(block):
                if piece and len(piece) + len(sent) > target:
                    out.append((heading, piece.strip()))
                    piece = ""
                piece += sent + " "
            buf = piece
            continue
        if buf and len(buf) + len(block) > target:
            flush()
        buf += block + " "
    flush()
    return out


# ----------------------------------------------------------------------------- keyword side
def _grams(text: str, n: int = 3) -> list[str]:
    """Character n-grams per word (with boundary marks). Tamil is agglutinative, so
    whole-word matching misses 'விடுப்பு' inside 'விடுப்பை'; n-grams do not."""
    found = words(unicodedata.normalize("NFC", text))
    grams: list[str] = []
    for w in found:
        if w.isdigit():
            grams.append(w)                                  # numbers match whole
            continue
        w = f"^{w}$"
        grams.extend(w[i:i + n] for i in range(max(1, len(w) - n + 1)))
    return grams


class KeywordIndex:
    """How much of the question's distinctive wording each passage contains (0..1).
    Rare n-grams count for more (IDF), so shared filler words score next to nothing."""

    def __init__(self, texts: list[str]) -> None:
        sets = [set(_grams(t)) for t in texts]
        df: Counter = Counter()
        where: dict[str, list[int]] = {}
        for i, g in enumerate(sets):
            df.update(g)
            for gram in g:
                where.setdefault(gram, []).append(i)
        n = self.size = len(texts)
        self.idf = {g: math.log(1 + (n - d + 0.5) / (d + 0.5)) for g, d in df.items()}
        self.unseen = math.log(1 + (n + 0.5) / 0.5) if n else 1.0
        # gram -> the passages that contain it, so a question costs its own few dozen grams
        # however many passages there are (it used to walk every passage: 80 ms at 20,000).
        self.where = {g: np.asarray(ix, dtype=np.int32) for g, ix in where.items()}

    def coverage(self, query: str) -> np.ndarray:
        q = set(_grams(query))
        total = sum(self.idf.get(g, self.unseen) for g in q) or 1.0
        out = np.zeros(self.size, dtype=np.float32)
        for g in q:
            ix = self.where.get(g)
            if ix is not None:
                out[ix] += self.idf[g]
        return out / total


# ----------------------------------------------------------------------------- embeddings
# What an upload reports while it runs: the step ("reading", "cutting", "embedding", "saving")
# and, while embedding, how many passages of how many are done.
Progress = Callable[[str, int, int], None]


class Embedder:
    """Multilingual sentence embeddings (normalised, so dot product = cosine)."""

    def __init__(self, model_id: str) -> None:
        import torch
        gpu.ready()                 # before any weights are read: see gpu.py
        from sentence_transformers import SentenceTransformer
        self.model_id = model_id
        self._lock = threading.Lock()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(model_id, device=device)
        self._model.max_seq_length = 512
        if device == "cuda":
            self._model.half()
        # Qwen3-Embedding (and E5-style models) want an instruction on the query side.
        self._query_prompt = "query" if "query" in (self._model.prompts or {}) else None

    def docs(self, texts: list[str], progress: Progress | None = None) -> np.ndarray:
        # A batch at a time, with a pause after each: a whole book under one lock made every
        # caller's search wait until the upload had finished, and so did handing the lock
        # straight back (a lock is not a queue: with no pause a question's vector waited up
        # to 27 s behind a 7,700-passage book; with 2 ms, 70 ms, and the book took 29 s for 28).
        out = []
        for i in range(0, len(texts), 16):
            with self._lock:
                out.append(self._model.encode(texts[i:i + 16], batch_size=16, normalize_embeddings=True,
                                              show_progress_bar=False))
            time.sleep(0.002)
            if progress:
                progress("embedding", min(i + 16, len(texts)), len(texts))
        return np.asarray(np.vstack(out), dtype=np.float32) if out else np.zeros((0, 1), dtype=np.float32)

    def query(self, text: str) -> np.ndarray:
        with self._lock:
            v = self._model.encode([text], prompt_name=self._query_prompt, normalize_embeddings=True,
                                   show_progress_bar=False)
        return np.asarray(v[0], dtype=np.float32)


class Reranker:
    """Cross-encoder that reads the question and a passage TOGETHER and scores how well
    the passage answers it (0..1). Slower than comparing vectors, so it only judges
    the few dozen candidates the vector search brings back. On the first real upload
    (a 60,000-word English novel, Tamil questions) it put the right passage first in
    5 of 6 cases where plain search had it anywhere from 1st to 10th."""

    def __init__(self, model_id: str) -> None:
        import torch
        gpu.ready()                 # before any weights are read: see gpu.py
        from sentence_transformers import CrossEncoder
        self.model_id = model_id
        self._lock = threading.Lock()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = CrossEncoder(model_id, device=device, max_length=512)
        if device == "cuda":
            self._model.model.half()

    def scores(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            return np.asarray(self._model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float32)


# ----------------------------------------------------------------------------- store
@dataclass
class Chunk:
    id: str
    doc_id: str
    doc: str            # file name shown to the user
    lang: str           # "ta" | "en"
    heading: str
    text: str
    seq: int = 0        # its place in its document (book.py); 0 where passages are not numbered
    page: int = 0       # the page it begins on, 0 if not known

    @property
    def indexed(self) -> str:
        return f"{self.heading}. {self.text}" if self.heading else self.text


@dataclass
class Hit:
    chunk: Chunk
    cosine: float       # meaning similarity between question and passage vectors
    score: float        # ordering score: cosine + keyword bonus, or the reranker's 0..1 verdict


class KnowledgeBase:
    def __init__(self, root: Path, embedder: Embedder) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 1), dtype=np.float32)
        self.keywords = KeywordIndex([])
        self._lock = threading.RLock()
        self._load()

    # ---- persistence
    def _load(self) -> None:
        cj, vn = self.root / "chunks.jsonl", self.root / "vectors.npy"
        if cj.exists():
            bad = 0
            for line in cj.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    self.chunks.append(Chunk(**json.loads(line)))
                except (ValueError, TypeError):
                    bad += 1
            if bad:
                log.error("%d unreadable passages in %s were skipped", bad, cj)
            try:
                self.vectors = np.load(vn)
            except (OSError, ValueError) as exc:        # missing or cut short: they can be rebuilt
                log.error("%s is unreadable (%s)", vn, exc)
                self.vectors = np.zeros((0, 1), dtype=np.float32)
            model = read_json(self.root / "meta.json", {}).get("model")
            if self.chunks and (model != self.embedder.model_id or len(self.chunks) != len(self.vectors)):
                log.warning("index was built with %s; re-embedding %d passages", model, len(self.chunks))
                self.vectors = self.embedder.docs([c.indexed for c in self.chunks])
                self._save()
        self.keywords = KeywordIndex([c.indexed for c in self.chunks])

    def _save(self) -> None:
        write_atomic(self.root / "chunks.jsonl", "\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in self.chunks))
        tmp = self.root / "vectors.npy.tmp"
        with open(tmp, "wb") as f:
            np.save(f, self.vectors)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.root / "vectors.npy")
        write_atomic(self.root / "meta.json", json.dumps({"model": self.embedder.model_id, "saved": time.time()}))

    def snapshot(self, keep: int = 7) -> Path | None:
        """A dated copy of the store (passages, vectors, names, descriptions) beside it, one
        per day, the last `keep` kept. Returns the folder written, or None if today's exists."""
        home = self.root.with_name(self.root.name + ".snapshots")
        day = home / time.strftime("%Y%m%d")
        if day.exists() or not self.chunks:
            return None
        with self._lock:
            tmp = home / (day.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            for f in self.root.iterdir():
                if f.is_file() and f.suffix in (".jsonl", ".npy", ".json"):
                    shutil.copy2(f, tmp / f.name)
            os.replace(tmp, day)
        for old in sorted(d for d in home.iterdir() if d.is_dir() and d.name.isdigit())[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
        return day

    # ---- changes
    def add_text(self, name: str, text: str, progress: Progress | None = None) -> dict:
        """Index one document. Returns its summary; raises ValueError if it has no usable text."""
        say = progress or (lambda *_: None)
        say("cutting", 0, 0)
        text, repaired = repair_ligatures(text[:MAX_CHARS])     # PDFs whose font lost "tt", "ti", "ft"…
        pieces = chunk_text(text)
        if sum(len(t) for _, t in pieces) < 40:
            raise ValueError("no readable text found (a scanned PDF needs OCR first)")
        doc_id = uuid.uuid4().hex[:10]
        new = [Chunk(uuid.uuid4().hex[:12], doc_id, name, language_of(t), h, t) for h, t in pieces]
        vecs = self.embedder.docs([c.indexed for c in new], progress)
        say("saving", 0, 0)
        with self._lock:
            self._delete_family(name)                        # re-uploading a file replaces it
            self.chunks.extend(new)
            self.vectors = vecs if self.vectors.shape[0] == 0 else np.vstack([self.vectors, vecs])
            self.keywords = KeywordIndex([c.indexed for c in self.chunks])
            self._save()
        langs = Counter(c.lang for c in new)
        return {"doc_id": doc_id, "name": name, "passages": len(new), "repaired_words": repaired,
                "language": "ta" if langs["ta"] >= langs["en"] else "en"}

    def add_file(self, path: Path, name: str | None = None) -> dict:
        return self.add_documents(path, name)[0]

    # Which PDFs with bookmarks are indexed as books (book.py): "ta" = Tamil ones, "all", "off".
    # ModelHub sets these three from the settings; the defaults are the settings' defaults.
    book_chunks = "ta"
    book_target = 600
    book_limit = 900

    def add_documents(self, path: Path, name: str | None = None, progress: Progress | None = None) -> list[dict]:
        """Index one file. Returns a summary per document it became: one, or one per part
        for a book too large to be a single document. `progress` is told each step."""
        name = name or path.name
        say = progress or (lambda *_: None)
        say("reading", 0, 0)
        if path.suffix.lower() != ".pdf":
            return [self.add_text(name, extract_text(path), progress)]
        report: dict = {}
        pages, marks = extract_pdf(path, progress, report)
        out = None
        if self.book_chunks != "off" and book.usable(marks, len(pages)):
            say("cutting", 0, 0)
            made = book.build(pages, marks)
            if made.sections and (self.book_chunks == "all" or book.language(made.sections) == "ta"):
                out = self._add_book(name, made, progress)
        out = out or [self.add_text(name, "\n\n".join(pages[:MAX_PDF_PAGES]), progress)]
        return [{**d, **report} for d in out]          # "ocr_pages": pages read by OCR, if any

    def _add_book(self, name: str, made: book.Book, progress: Progress | None = None) -> list[dict]:
        size = sum(s.size for s in made.sections)
        if size < 40:
            raise ValueError("no readable text found (a scanned PDF needs OCR first)")
        if size > MAX_BOOK_CHARS:
            raise ValueError(f"this PDF is too large to index ({size:,} characters of text)")
        docs = book.documents(made, name, self.book_target, self.book_limit, MAX_CHARS)
        fix = looks_damaged("\n".join(p.text for _, ps in docs for p in ps[:200]))
        new: list[Chunk] = []
        out: list[dict] = []
        for doc_name, ps in docs:
            doc_id = uuid.uuid4().hex[:10]
            repaired = 0
            mine = []
            for p in ps:
                text = p.text
                if fix:                                      # PDFs whose font lost "tt", "ti", "ft"…
                    text, n = repair_ligatures(text, force=True)
                    repaired += n
                mine.append(Chunk(uuid.uuid4().hex[:12], doc_id, doc_name, language_of(text), p.heading, text, p.seq, p.page))
            if not mine:
                continue
            langs = Counter(c.lang for c in mine)
            new += mine
            out.append({"doc_id": doc_id, "name": doc_name, "passages": len(mine), "repaired_words": repaired,
                        "language": "ta" if langs["ta"] >= langs["en"] else "en"})
        log.info("%s indexed as a book: %d documents, %d passages (%s)", name, len(out), len(new),
                 ", ".join(f"{k} {v}" for k, v in made.report.items()))
        vecs = self.embedder.docs([c.indexed for c in new], progress)
        if progress:
            progress("saving", 0, 0)
        with self._lock:
            self._delete_family(name)
            self.chunks.extend(new)
            self.vectors = vecs if self.vectors.shape[0] == 0 else np.vstack([self.vectors, vecs])
            self.keywords = KeywordIndex([c.indexed for c in self.chunks])
            self._save()
        return out

    def add_chunks(self, new: list[Chunk], progress: Progress | None = None) -> None:
        """Indexes passages made elsewhere (twin.py: the English copy of a Tamil file).
        Documents of the same names are replaced."""
        vecs = self.embedder.docs([c.indexed for c in new], progress)
        if progress:
            progress("saving", 0, 0)
        with self._lock:
            for doc in {c.doc for c in new}:
                self.delete_named(doc, save=False)
            self.chunks.extend(new)
            self.vectors = vecs if self.vectors.shape[0] == 0 else np.vstack([self.vectors, vecs])
            self.keywords = KeywordIndex([c.indexed for c in self.chunks])
            self._save()

    def _delete_family(self, name: str) -> None:
        """Removes the file `name` was indexed from, however many documents it became. Not saved."""
        for doc in {c.doc for c in self.chunks if c.doc == name or c.doc.startswith(name + book.PART_SEP)}:
            self.delete_named(doc, save=False)

    def delete_named(self, name: str, save: bool = True) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self.chunks) if c.doc != name]
            removed = len(self.chunks) - len(keep)
            if removed:
                self.chunks = [self.chunks[i] for i in keep]
                self.vectors = self.vectors[keep] if keep else np.zeros((0, 1), dtype=np.float32)
                self.keywords = KeywordIndex([c.indexed for c in self.chunks])
                if save:
                    self._save()
            return removed

    def delete(self, doc_id: str) -> int:
        names = {c.doc for c in self.chunks if c.doc_id == doc_id}
        return sum(self.delete_named(n) for n in names)

    def repair_stored(self, name: str) -> int:
        """Repair ligature damage in a document that is already indexed (the uploaded
        file is not kept, so the stored passages are fixed in place) and re-embed the
        passages that changed. Returns the number of words repaired."""
        with self._lock:
            idx = [i for i, c in enumerate(self.chunks) if c.doc == name]
            if not idx or not looks_damaged("\n".join(self.chunks[i].text for i in idx)):
                return 0
            total, changed = 0, []
            for i in idx:
                c = self.chunks[i]
                text, n = repair_ligatures(c.text, force=True)
                heading, m = repair_ligatures(c.heading, force=True)
                if n or m:
                    c.text, c.heading = text, heading
                    total += n + m
                    changed.append(i)
            if changed:
                self.vectors[changed] = self.embedder.docs([self.chunks[i].indexed for i in changed])
                self.keywords = KeywordIndex([c.indexed for c in self.chunks])
                self._save()
            return total

    def has_language(self, lang: str) -> bool:
        return any(c.lang == lang for c in self.chunks)

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "name": c.doc, "passages": 0, "ta": 0, "en": 0})
            d["passages"] += 1
            d[c.lang] += 1
        return [{"doc_id": d["doc_id"], "name": d["name"], "passages": d["passages"],
                 "language": "ta" if d["ta"] >= d["en"] else "en"} for d in docs.values()]

    # ---- search
    def search(self, question: str, k: int = 3, keyword_weight: float = 0.06,
               prefer_doc: str = "", prefer_weight: float = 0.06) -> list[Hit]:
        """Meaning first, wording as a tie-breaker. The vector ranks across languages;
        the keyword bonus applies only to passages in the question's own language,
        because Tamil wording cannot match English text and would only add noise."""
        with self._lock:
            if not self.chunks:
                return []
            cos = self.vectors @ self.embedder.query(question)
            same = np.array([c.lang == language_of(question) for c in self.chunks])
            score = cos + keyword_weight * self.keywords.coverage(question) * same
            if prefer_doc:
                # Conversation continuity: a follow-up is most likely about the document
                # the previous answer came from.
                score = score + prefer_weight * np.array([c.doc == prefer_doc for c in self.chunks])
            order = np.argsort(-score)[:k]
            return [Hit(self.chunks[int(i)], float(cos[i]), float(score[i])) for i in order]

    def worded(self, question: str, k: int, floor: float = 0.3) -> list[Hit]:
        """The passages that share most of the question's distinctive wording, in its own
        language: candidates the vector search can miss. A list of characters is one passage
        per few names, and "Who is Kundavai?" is nearer in meaning to forty scenes she appears
        in than to the line that says who she is; that line does contain her name.

        (Tried 2026-12-11 and not kept: the same search with each passage read together with
        the one before and after it, for scenes whose dialogue says "you" where the passage
        before names the person. 10 or 20 such candidates more changed nothing: the passage
        with the answer was among those shown for 61 of 83 and 42 of 45 book questions with
        and without them, because the reranker reads the passage alone and rates it as before.)"""
        with self._lock:
            if not self.chunks or k <= 0:
                return []
            lang = language_of(question)
            cover = self.keywords.coverage(question) * np.array([c.lang == lang for c in self.chunks])
            order = [int(i) for i in np.argsort(-cover)[:k] if cover[i] >= floor]
            return [Hit(self.chunks[i], 0.0, float(cover[i])) for i in order]
