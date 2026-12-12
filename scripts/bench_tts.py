"""Voice comparison for the TTS seam: every voice says the same Tamil sentences.

For each voice: time to first audio, speed relative to real time, and a round trip
through Whisper (character error rate of what the ASR hears back) as a rough,
automatic intelligibility check. WAVs are saved for listening: reports/voices/.
Naturalness has to be judged by ear.

    .venv/bin/python scripts/bench_tts.py            # all voices the agent offers
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from bench_asr import edits, norm                     # noqa: E402
from duplex.config import Settings                    # noqa: E402
from duplex.models import ModelHub                    # noqa: E402
from duplex.textnorm import for_speech                # noqa: E402

SENTENCES = [
    "வணக்கம்! நான் உங்கள் தமிழ் குரல் உதவியாளர்.",
    "கவலைப்படாதீங்க, எல்லாம் சரியாயிடும். ஒரு கப் டீ குடிங்க.",
    "மொத்தம் 2,450 ரூபாய் ஆகும். நாளை காலை டெலிவரி வரும்.",
    "மதுரையில் ஜிகர்தண்டா மற்றும் பரோட்டா ரொம்ப பிரபலம், கண்டிப்பாக சாப்பிட்டுப் பாருங்கள்.",
    "உங்க அம்மா சீக்கிரம் குணமடைய வேண்டிக்கிறேன்.",
]


def to16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return wav
    n = int(wav.size * 16000 / sr)
    return np.interp(np.linspace(0, wav.size - 1, n), np.arange(wav.size), wav).astype(np.float32)


async def main() -> None:
    hub = ModelHub(Settings())
    hub.load()
    out = ROOT / "reports" / "voices"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in await hub.voices():
        vid = v["id"]
        firsts, gen, dur, ce, cn = [], 0.0, 0.0, 0, 0
        for i, raw in enumerate(SENTENCES):
            text = for_speech(raw)
            t0, first, parts, rate = time.perf_counter(), None, [], 16000
            async for wav, rate in hub.speak(text, vid):
                first = first or time.perf_counter() - t0
                parts.append(wav)
            took = time.perf_counter() - t0
            wav = np.concatenate(parts)
            sf.write(out / f"{vid}-{i + 1}.wav", wav, rate, subtype="PCM_16")
            heard = hub.asr.transcribe(to16k(wav, rate))
            r, h = norm(text).replace(" ", ""), norm(heard).replace(" ", "")
            ce += edits(list(r), list(h))
            cn += len(r)
            firsts.append(first)
            gen += took
            dur += wav.size / rate
        row = {"voice": vid, "label": v["label"], "first_audio_ms": round(1000 * sorted(firsts)[len(firsts) // 2]),
               "x_realtime": round(gen / dur, 2), "seconds_of_speech": round(dur, 1),
               "roundtrip_cer_pct": round(100 * ce / cn, 1)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (ROOT / "reports" / "tts-voices.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
