"""Tamil ASR comparison on real speech (FLEURS ta_in test), for the ASR seam.

Measures word/character error rate and per-utterance latency for each backend,
on clips of conversational length. Run from the project root:

    .venv/bin/python scripts/bench_asr.py whisper-large-v3 tamil-medium tamil-large-v2 [--n 40]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tarfile
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duplex.config import Settings                      # noqa: E402
from duplex.models import NemotronASR, WhisperASR       # noqa: E402

DATA = ROOT / "data" / "fleurs_ta" / "data" / "ta_in"
BACKENDS = {
    "whisper-large-v3": lambda: WhisperASR("openai/whisper-large-v3"),
    "whisper-turbo": lambda: WhisperASR("openai/whisper-large-v3-turbo"),
    "tamil-medium": lambda: WhisperASR("vasista22/whisper-tamil-medium"),
    "tamil-large-v2": lambda: WhisperASR("vasista22/whisper-tamil-large-v2"),
    # the same recogniser told the names of the documents in the knowledge base: news
    # sentences name nobody from them, so this must change nothing (duplex/hearing.py)
    "tamil-medium-told": lambda: Told(WhisperASR("vasista22/whisper-tamil-medium")),
    "nemotron": lambda: NemotronASR(Settings().nemotron_url, Settings().nemotron_model),
}


def load_clips(n: int, max_s: float = 12.0) -> list[tuple[str, np.ndarray, str]]:
    wav_dir = DATA / "audio" / "test"
    if not wav_dir.exists():
        with tarfile.open(DATA / "audio" / "test.tar.gz") as tar:
            tar.extractall(DATA / "audio", filter="data")
    rows, seen = [], set()
    with open(DATA / "test.tsv", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            name, ref = r[1], r[2]
            if ref in seen:                       # one speaker per sentence
                continue
            path = wav_dir / name
            if not path.exists():
                continue
            wav, sr = sf.read(path, dtype="float32")
            if sr != 16000 or wav.ndim != 1 or not (2.0 <= wav.size / sr <= max_s):
                continue
            seen.add(ref)
            rows.append((name, wav, ref))
            if len(rows) >= n:
                break
    return rows


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    text = "".join(c if (c.isalnum() or unicodedata.category(c).startswith("M")) else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def edits(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class Told:
    """A recogniser given the knowledge base's names, as the live server gives them."""

    def __init__(self, asr: WhisperASR) -> None:
        from duplex.glossary import NameGlossary
        from duplex.hearing import Hints
        s = Settings()
        names = [ta for d in NameGlossary(Path(s.rag_dir)).docs.values() for ta in d["names"].values() if ta]
        self.asr, self.hints = asr, Hints(names)

    def transcribe(self, wav: np.ndarray, language: str = "ta") -> str:
        return self.asr.transcribe(wav, language, None, self.hints)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("backends", nargs="+", choices=list(BACKENDS))
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    clips = load_clips(args.n)
    secs = sum(w.size for _, w, _ in clips) / 16000
    print(f"{len(clips)} clips, {secs:.0f} s of speech, mean {secs / len(clips):.1f} s")
    (ROOT / "reports").mkdir(exist_ok=True)
    for name in args.backends:
        asr = BACKENDS[name]()
        asr.transcribe(clips[0][1])                                   # warm-up
        we = wn = ce = cn = 0
        lat, rows = [], []
        for clip, wav, ref in clips:
            t = time.perf_counter()
            hyp = asr.transcribe(wav)
            lat.append(time.perf_counter() - t)
            r, h = norm(ref), norm(hyp)
            we += edits(r.split(), h.split()); wn += len(r.split())
            ce += edits(list(r.replace(" ", "")), list(h.replace(" ", ""))); cn += len(r.replace(" ", ""))
            rows.append({"clip": clip, "seconds": round(wav.size / 16000, 1), "ref": ref, "hyp": hyp,
                         "latency_ms": round(lat[-1] * 1000)})
        lat.sort()
        summary = {"backend": name, "clips": len(clips), "wer_pct": round(100 * we / wn, 1),
                   "cer_pct": round(100 * ce / cn, 1), "latency_median_ms": round(lat[len(lat) // 2] * 1000),
                   "latency_p90_ms": round(lat[int(len(lat) * 0.9)] * 1000),
                   "realtime_factor": round(sum(lat) / secs, 3)}
        (ROOT / "reports" / f"asr-{name}.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
        print(json.dumps(summary))
        del asr


if __name__ == "__main__":
    main()
