"""A short description of each document, kept beside the index and offered to search
as one more passage.

"Do you know anything about Ponniyin Selvan?" was declined with the whole novel loaded:
no passage of a book says what the book is, so nothing matched. The overview is three or
four sentences written once per document by the answering model from the document's own
opening and a few passages further in; it is never stored among the passages, so the
index holds only what was uploaded.

(Also tried for the same conversation: correcting misheard names in the transcript by
spelling distance to the document's name glossary. It fixed "குந்தவி" and "பூங்குளலி",
and it also turned "வாரம்" into "வாணர்" and "இயந்திரம்" into "இந்திரன்". Without a
Tamil word list to tell a word from a misheard name, it is not safe.)
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .rag import read_json, write_atomic

HEADING = {"ta": "இந்த ஆவணத்தைப் பற்றி", "en": "About this document"}
SYSTEM = {
    "en": ("Below are the title and sample passages of one document. Describe the document in three or four short "
           "sentences. Begin with its title, like this: \"<title> is a ...\". If the text names who wrote it, say so in a "
           "sentence of its own: \"It was written by ...\" (for a translation that is the original author; name the "
           "translator separately: \"It was translated by ...\"). Then say what it is about, naming its main people or "
           "subjects. Use only what the text shows. Plain sentences, no lists."),
    "ta": ("கீழே ஒரு ஆவணத்தின் தலைப்பும் சில பகுதிகளும் உள்ளன. ஆவணத்தின் தலைப்பைச் சொல்லித் தொடங்கி, இது என்ன வகையான ஆவணம், "
           "யாருடையது, எதைப் பற்றியது என்பதை மூன்று அல்லது நான்கு சிறிய வாக்கியங்களில் தமிழில் சொல்லுங்கள். ஆவணத்தில் உள்ளதை "
           "மட்டும் பயன்படுத்துங்கள். பட்டியல் வேண்டாம்."),
}


# A question that is about the document itself ("who wrote this book?", "what files do you
# have?", "tell me the story") shares no words with its description, so the description
# scores low. When such a word is in the question and no passage matches well, the
# description is put first.
ABOUT_WORDS = {
    "ta": ("ஆவண", "புத்தக", "நூல்", "நூலை", "நூலின்", "நாவல்", "கோப்பு", "கதை"),
    "en": ("document", "book", "file", "novel", "story", "pdf"),
}
WEAK_MATCH = 0.35        # the reranker's verdict below which "no passage matches well"


def asks_about_document(*forms: str) -> bool:
    """Any form of the question (as asked, translated, spelled out) names a document as such."""
    text = " ".join(f for f in forms if f).lower()
    return any(w in text for words in ABOUT_WORDS.values() for w in words)


def sample(chunks: list, each: int = 600, cap: int = 7200) -> str:
    """Text to describe a document from: its first two passages, the six longest of its
    first sixty (front matter is short; an introduction or a summary is not) and four
    spread over the rest."""
    n = len(chunks)
    early = sorted(sorted(range(min(60, n)), key=lambda i: -len(chunks[i].text))[:6])
    rest = list(range(60, n, max(1, (n - 60) // 4)))[:4] if n > 60 else []
    out, total = [], 0
    for i in dict.fromkeys(list(range(min(2, n))) + early + rest):
        c = chunks[i]
        piece = (f"{c.heading}: " if c.heading else "") + c.text[:each]
        if total + len(piece) > cap:
            break
        out.append(piece)
        total += len(piece)
    return "\n---\n".join(out)


class Overviews:
    """{document name: {"lang": "ta"|"en", "text": str}} as one JSON file beside the index."""

    def __init__(self, root: Path) -> None:
        self.path = Path(root) / "about.json"
        self._lock = threading.RLock()
        self.docs: dict[str, dict] = read_json(self.path, {})

    def _save(self) -> None:
        write_atomic(self.path, json.dumps(self.docs, ensure_ascii=False, indent=1))

    def put(self, doc: str, lang: str, text: str) -> None:
        with self._lock:
            self.docs[doc] = {"lang": lang, "text": text.strip()[:1200]}
            self._save()

    def remove(self, doc: str) -> None:
        with self._lock:
            if self.docs.pop(doc, None) is not None:
                self._save()
