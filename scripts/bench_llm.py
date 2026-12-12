"""Tamil voice-conversation benchmark for the LLM seam.

Runs the same spoken-style Tamil prompts through every running backend, with the
exact settings the voice agent uses (system prompt, thinking off, max_tokens), and
records latency (time to first token / first sentence, tokens per second) plus
automatic checks. The answers are saved for a human read: fluency and correctness
of Tamil cannot be scored by a script.

    .venv/bin/python scripts/bench_llm.py [backend ...]
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duplex.chunker import SentenceChunker          # noqa: E402
from duplex.config import llm_backends              # noqa: E402
from duplex.models import StreamingLLM              # noqa: E402
from duplex.textnorm import strip_reasoning         # noqa: E402

# id, category, turns (user turns; earlier ones are answered by the model itself), expected keywords (any)
PROMPTS = [
    ("greet", "small talk", ["வணக்கம்! எப்படி இருக்கீங்க?"], None),
    ("colloquial", "spoken Tamil", ["இன்னைக்கு ஆபீஸ்ல ரொம்ப டென்ஷன். மனசு சரியில்ல. என்ன பண்ணலாம்?"], None),
    ("tanglish", "romanised input", ["Naalaiku Chennai-la irundhu Madurai poganum. Train-a bus-a, edhu better?"], None),
    ("advice", "practical advice", ["என் பையனுக்கு பத்து வயசு. படிப்புல கவனம் இல்ல. எப்படி ஊக்கப்படுத்துறது?"], None),
    ("cook", "how-to", ["சாம்பார் செய்ய என்னென்ன பொருள் வேணும்? சுருக்கமா சொல்லுங்க."], ["பருப்பு"]),
    ("fact_capital", "fact", ["தமிழ்நாட்டின் தலைநகரம் எது?"], ["சென்னை"]),
    ("fact_kural", "fact", ["திருக்குறளை எழுதியவர் யார்?"], ["திருவள்ளுவர்", "வள்ளுவர்"]),
    ("fact_river", "fact", ["மதுரை நகரம் எந்த ஆற்றின் கரையில் இருக்கிறது?"], ["வைகை"]),
    ("fact_pongal", "culture", ["பொங்கல் பண்டிகை எந்த தமிழ் மாதத்தில் கொண்டாடப்படுகிறது?"], ["தை"]),
    ("math", "reasoning", ["ஒரு கிலோ அரிசி அறுபது ரூபாய். மூன்றரை கிலோ வாங்கினால் எவ்வளவு ஆகும்?"], ["இருநூற்று பத்து", "210", "இருநூற்றுப் பத்து", "இருநூற்றி பத்து"]),
    ("one_sentence", "instruction", ["மழை எப்படி பெய்கிறது என்று ஒரே ஒரு வாக்கியத்தில் சொல்லுங்கள்."], None),
    ("empathy", "emotional", ["என் அம்மாவுக்கு உடம்பு சரியில்ல, ஆஸ்பத்திரில இருக்காங்க. ரொம்ப பயமா இருக்கு."], None),
    ("unknown", "honesty", ["நேத்து எங்க தெருவுல நடந்த கல்யாணத்துல மாப்பிள்ளை பேரு என்ன?"], None),
    ("memory", "multi-turn", ["என் பேரு கார்த்திக். நான் கோயம்புத்தூர்ல இருக்கேன்.",
                              "நாளைக்கு எங்க ஊர்ல மழை வருமான்னு தெரியல. குடை எடுத்துட்டு போகணுமா?",
                              "சரி, என் பேரு என்ன, நான் எந்த ஊர்ல இருக்கேன்னு ஞாபகம் இருக்கா?"],
     ["கார்த்திக்"]),
    ("followup", "multi-turn", ["எனக்கு ஒரு நல்ல தமிழ் புத்தகம் பரிந்துரை செய்யுங்க.",
                                "அது யார் எழுதினது? எதைப் பத்தின கதை?"], None),
]

TAMIL = re.compile(r"[஀-௿]")
LATIN = re.compile(r"[A-Za-z]")
MARKUP = re.compile(r"[*#`_|]|^\s*[-•]\s|^\s*\d+[.)]\s", re.M)


def tamil_ratio(text: str) -> float:
    ta, la = len(TAMIL.findall(text)), len(LATIN.findall(text))
    return ta / (ta + la) if ta + la else 0.0


def looped(text: str) -> bool:
    """A phrase of 4+ words repeated three times or more."""
    w = text.split()
    grams = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return any(grams.count(g) >= 3 for g in set(grams))


async def ask(llm: StreamingLLM, history: list[dict]) -> dict:
    msgs = ([{"role": "system", "content": llm.backend.system_prompt}] if llm.backend.system_prompt else []) + history
    chunker = SentenceChunker()
    text, t0, ttft, tfs, pieces = "", time.perf_counter(), None, None, 0
    async for piece in llm.stream(msgs):
        if ttft is None:
            ttft = time.perf_counter() - t0
        text += piece
        pieces += 1
        if tfs is None and chunker.push(strip_reasoning(text)):
            tfs = time.perf_counter() - t0
    total = time.perf_counter() - t0
    text = strip_reasoning(text).strip()
    gen = max(total - (ttft or 0), 1e-6)
    return {"text": text, "ttft_ms": round((ttft or total) * 1000), "first_sentence_ms": round((tfs or total) * 1000),
            "total_ms": round(total * 1000), "tok_per_s": round(pieces / gen, 1)}


async def run(name: str) -> dict | None:
    llm = StreamingLLM(llm_backends()[name])
    if not await llm.available():
        print(f"-- {name}: not running, skipped")
        await llm.aclose()
        return None
    await ask(llm, [{"role": "user", "content": "வணக்கம்"}])        # warm-up
    rows = []
    for pid, cat, turns, expect in PROMPTS:
        history: list[dict] = []
        r = {}
        for user in turns:
            history.append({"role": "user", "content": user})
            r = await ask(llm, history)
            history.append({"role": "assistant", "content": r["text"]})
        text = r["text"]
        r.update(id=pid, category=cat, prompt=turns[-1],
                 tamil_ratio=round(tamil_ratio(text), 2), markup=bool(MARKUP.search(text)),
                 looped=looped(text), empty=not text,
                 sentences=len([s for s in re.split(r"[.!?\n]+", text) if s.strip()]),
                 expected=None if expect is None else any(e in text for e in expect))
        rows.append(r)
        print(f"[{name}] {pid:13s} ttft {r['ttft_ms']:5d} ms  {r['tok_per_s']:5.1f} tok/s  ta={r['tamil_ratio']}  "
              f"{'OK ' if r['expected'] else ('-- ' if r['expected'] is None else 'MISS')} {text[:110]!r}")
    await llm.aclose()
    facts = [r for r in rows if r["expected"] is not None]
    med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2]          # noqa: E731
    summary = {
        "backend": name, "label": llm.backend.label,
        "median_ttft_ms": med("ttft_ms"), "median_first_sentence_ms": med("first_sentence_ms"),
        "median_tok_per_s": med("tok_per_s"),
        "checks_passed": f"{sum(r['expected'] for r in facts)}/{len(facts)}",
        "tamil_script_mean": round(sum(r["tamil_ratio"] for r in rows) / len(rows), 2),
        "answers_with_markup": sum(r["markup"] for r in rows),
        "answers_looping": sum(r["looped"] for r in rows),
        "empty_answers": sum(r["empty"] for r in rows),
        "mean_sentences": round(sum(r["sentences"] for r in rows) / len(rows), 1),
    }
    return {"summary": summary, "rows": rows}


async def main() -> None:
    names = sys.argv[1:] or list(llm_backends())
    out_dir = Path(__file__).resolve().parents[1] / "reports"
    out_dir.mkdir(exist_ok=True)
    for name in names:
        res = await run(name)
        if res is None:
            continue
        (out_dir / f"llm-{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(json.dumps(res["summary"], ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
