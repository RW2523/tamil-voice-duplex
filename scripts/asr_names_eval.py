"""Does the recogniser hear the NAMES? Spoken questions about the book in the
knowledge base, said by four synthetic voices and replayed as a laptop microphone
in a room would pick them up (echo + background noise), then transcribed.

FLEURS (scripts/bench_asr.py) measures real voices on news sentences; this measures
the words the bot actually depends on. Synthetic voices are easier than a real one,
so read the numbers as a comparison between recognisers, not as what a person gets.

    .venv/bin/python scripts/asr_names_eval.py large-v3 tamil-medium tamil-large-v2
    .venv/bin/python scripts/asr_names_eval.py tamil-large-v2 --show     # every miss
    .venv/bin/python scripts/asr_names_eval.py tamil-medium --told       # told the names (duplex/hearing.py)

The audio is synthesised once (voice server on :8220 + MMS) and kept in data/asr_names.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duplex.config import Settings                      # noqa: E402
from duplex.models import WhisperASR                    # noqa: E402

SR = 16000
OUT = ROOT / "data" / "asr_names"
VOICES = ["jaya", "kavitha", "male-generic", "mms"]
MODELS = {
    "large-v3": "openai/whisper-large-v3",
    "tamil-medium": "vasista22/whisper-tamil-medium",
    "tamil-large-v2": "vasista22/whisper-tamil-large-v2",
}

# (what is said, the name stems that must survive). Stems, because Tamil glues case
# endings on: "செல்வனைப்" still contains "செல்வன".
SENTENCES = [
    ("பொன்னியின் செல்வன் பற்றி உங்களுக்கு ஏதாவது தெரியுமா?", ["பொன்னியின்", "செல்வன"]),
    ("பொன்னியின் செல்வனைப் பற்றிச் சொல்லுங்கள்.", ["பொன்னியின்", "செல்வன"]),
    ("அருள்மொழிவர்மன் என்பவர் யார்?", ["அருள்மொழி"]),
    ("வந்தியத்தேவன் யார்?", ["வந்தியத்தேவன"]),
    ("நந்தினி யாருடைய மனைவி?", ["நந்தினி"]),
    ("குந்தவை யாருடைய மகள்?", ["குந்தவை"]),
    ("ஆழ்வார்க்கடியான் நம்பி யார்?", ["ஆழ்வார்க்கடியான"]),
    ("பூங்குழலி எங்கே வாழ்கிறாள்?", ["பூங்குழலி"]),
    ("பழுவேட்டரையர் யார்?", ["பழுவேட்டரைய"]),
    ("சுந்தர சோழர் எங்கே இருக்கிறார்?", ["சுந்தர", "சோழ"]),
    ("ஆதித்த கரிகாலன் எங்கே இறந்தான்?", ["ஆதித்த", "கரிகால"]),
    ("மந்தாகினி யார்?", ["மந்தாகினி"]),
    ("கந்தமாறன் யாருடைய நண்பன்?", ["கந்தமாற"]),
    ("மணிமேகலை யாரை விரும்பினாள்?", ["மணிமேகலை"]),
    ("ரவிதாசன் என்ன செய்ய முயன்றான்?", ["ரவிதாச"]),
    ("மதுராந்தகன் யார்?", ["மதுராந்தக"]),
    ("வானதி யாரை மணந்தாள்?", ["வானதி"]),
    ("தஞ்சாவூர் கோட்டையின் தளபதி யார்?", ["தஞ்சாவூர்"]),
    ("கடம்பூர் மாளிகையில் என்ன நடந்தது?", ["கடம்பூர்"]),
    ("கோடிக்கரையில் யார் வாழ்கிறார்கள்?", ["கோடிக்கரை"]),
    ("சேந்தன் அமுதன் யார்?", ["சேந்தன", "அமுத"]),
    ("அநிருத்தர் யாருடைய அமைச்சர்?", ["அநிருத்த"]),
    ("பார்த்திபேந்திரன் யார்?", ["பார்த்திபேந்திர"]),
    ("இலங்கையில் அருள்மொழியைக் காப்பாற்றியது யார்?", ["இலங்கை", "அருள்மொழி"]),
    ("வந்தியத்தேவன் குந்தவையை எங்கே சந்தித்தான்?", ["வந்தியத்தேவன", "குந்தவை"]),
    ("நந்தினியின் தாய் யார்?", ["நந்தினி"]),
    ("காவிரி ஆற்றில் அருள்மொழியைக் காப்பாற்றிய பெண் யார்?", ["காவிரி", "அருள்மொழி"]),
    ("சம்புவரையர் மாளிகை எங்கே இருக்கிறது?", ["சம்புவரைய"]),
    ("கல்கி கிருஷ்ணமூர்த்தி எழுதிய புத்தகம் எது?", ["கல்கி", "கிருஷ்ணமூர்த்தி"]),
    ("மலையமான் யாருடைய தாத்தா?", ["மலையமான"]),
    # no names: the everyday sentences from the same conversation must not get worse
    ("அந்தப் பெண்ணின் பெயர் என்ன?", []),
    ("எனக்கு ஒரு கதை சொல்லுங்கள்.", []),
    ("இல்லை, அவரைக் காப்பாற்றிய பெண்ணின் பெயர் என்ன?", []),
    ("இந்தப் புத்தகத்தை எழுதியவர் யார்?", []),
    ("அவர் யாரைத் திருமணம் செய்து கொண்டார்?", []),
    ("கதையின் முடிவில் என்ன நடக்கிறது?", []),
]


def squash(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "".join(c for c in text if c.isalnum() or unicodedata.category(c).startswith("M"))


def edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# ------------------------------------------------------------------ the audio
def resample(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return wav
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr, SR)
    return resample_poly(wav, SR // g, sr // g).astype(np.float32)


def parler(text: str, voice: str) -> np.ndarray:
    req = urllib.request.Request(
        f"{Settings().parler_url.rstrip('/')}/synthesize", method="POST",
        data=json.dumps({"text": text, "voice": voice}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        sr = int(r.headers["X-Sample-Rate"])
        pcm = np.frombuffer(r.read(), dtype=np.int16).astype(np.float32) / 32768
    return resample(pcm, sr)


def mms_factory():
    import torch
    from transformers import AutoTokenizer, VitsModel
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-tam")
    model = VitsModel.from_pretrained("facebook/mms-tts-tam").eval()

    def say(text: str) -> np.ndarray:
        with torch.no_grad():
            wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
        return resample(wav.astype(np.float32), model.config.sampling_rate)
    return say


def in_a_room(wav: np.ndarray, seed: int) -> np.ndarray:
    """A laptop microphone a metre away: echo (0.4 s decay) plus hiss 12 dB below the voice."""
    rng = np.random.default_rng(seed)
    n = int(0.4 * SR)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    tail[0] = 0.0
    ir = np.concatenate([[1.0], 0.25 * tail / np.sqrt((tail ** 2).sum())])
    wet = np.convolve(wav, ir)[: wav.size + n // 2]
    noise = rng.standard_normal(wet.size)
    noise = np.convolve(noise, np.ones(8) / 8, mode="same")            # darker than white
    level = np.sqrt((wet ** 2).mean()) / np.sqrt((noise ** 2).mean()) / (10 ** (12 / 20))
    out = wet + level * noise
    return (0.5 * out / max(1e-6, np.abs(out).max())).astype(np.float32)


def clips() -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    mms = None
    rows = []
    for i, (text, names) in enumerate(SENTENCES):
        for voice in VOICES:
            path = OUT / f"{i:02d}-{voice}.wav"
            if not path.exists():
                if voice == "mms":
                    mms = mms or mms_factory()
                    wav = mms(text)
                else:
                    wav = parler(text, voice)
                sf.write(path, wav, SR)
            wav, _ = sf.read(path, dtype="float32")
            pad = np.zeros(SR // 4, dtype=np.float32)
            wav = np.concatenate([pad, wav, pad])
            rows.append({"text": text, "names": names, "voice": voice, "room": False, "wav": wav})
            rows.append({"text": text, "names": names, "voice": voice, "room": True,
                         "wav": in_a_room(wav, seed=i * 10 + VOICES.index(voice))})
    return rows


# ------------------------------------------------------------------ the measurement
def measure(asr, rows: list[dict], show: bool, prompt=None, hints=None) -> dict:
    asr.transcribe(rows[0]["wav"], "ta")
    tally = {}
    lat = []
    for r in rows:
        t = time.perf_counter()
        hyp = asr.transcribe(r["wav"], "ta", prompt, hints)
        lat.append(time.perf_counter() - t)
        ref_s, hyp_s = squash(r["text"]), squash(hyp)
        heard = [n for n in r["names"] if squash(n) in hyp_s]
        for key in ("all", "room" if r["room"] else "clean"):
            t_ = tally.setdefault(key, {"names": 0, "names_ok": 0, "sent": 0, "sent_ok": 0, "ce": 0, "cn": 0,
                                        "plain": 0, "plain_ok": 0})
            t_["names"] += len(r["names"]); t_["names_ok"] += len(heard)
            t_["sent"] += 1; t_["sent_ok"] += ref_s == hyp_s
            t_["ce"] += edits(ref_s, hyp_s); t_["cn"] += len(ref_s)
            if not r["names"]:
                t_["plain"] += 1; t_["plain_ok"] += ref_s == hyp_s
        if show and (len(heard) < len(r["names"]) or (not r["names"] and ref_s != hyp_s)):
            print(f"   [{r['voice']}{' room' if r['room'] else ''}] {r['text']}\n      -> {hyp}")
    lat.sort()
    out = {}
    for key, t_ in tally.items():
        out[key] = {"names": f"{t_['names_ok']}/{t_['names']}", "whole sentence": f"{t_['sent_ok']}/{t_['sent']}",
                    "plain sentences": f"{t_['plain_ok']}/{t_['plain']}",
                    "cer_pct": round(100 * t_["ce"] / t_["cn"], 1)}
    out["latency_median_ms"] = round(lat[len(lat) // 2] * 1000)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--prompt", default=None, help="text to bias the recogniser with (names)")
    ap.add_argument("--told", action="store_true",
                    help="tell the recogniser the knowledge base's names, as the live server does")
    args = ap.parse_args()
    hints = None
    if args.told:
        from duplex.glossary import NameGlossary
        from duplex.hearing import Hints
        s = Settings()
        hints = Hints([ta for d in NameGlossary(Path(s.rag_dir)).docs.values() for ta in d["names"].values() if ta])
    rows = clips()
    print(f"{len(rows)} clips ({len(SENTENCES)} sentences x {len(VOICES)} voices x clean/room)")
    for name in args.models:
        asr = WhisperASR(MODELS.get(name, name), "ta")
        res = measure(asr, rows, args.show, args.prompt, hints)
        print(name, json.dumps(res, ensure_ascii=False))
        del asr


if __name__ == "__main__":
    main()
