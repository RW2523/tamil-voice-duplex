"""End-to-end test of the document (RAG) path through the live server.

  1. upload the Tamil and English test files through the real upload API
  2. TYPED Tamil questions over the WebSocket: all 23 from data/rag_eval/questions.json
  3. SPOKEN Tamil questions: synthesised speech -> Whisper -> search -> LLM -> voice
  4. English mode: typed and spoken English questions against both files
  5. clean up (remove the test files) unless --keep

    .venv/bin/python scripts/rag_e2e.py [--base http://127.0.0.1:8200] [--keep]
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sim_client import SR, Caller                      # noqa: E402

EVAL = ROOT / "data" / "rag_eval"
SPEC = json.loads((EVAL / "questions.json").read_text())
REFUSAL_EN = "not in my documents"

ENGLISH = [   # (question, acceptable substrings in the answer, expected source file) — None = must decline
    ("How many days of casual leave do employees get in a year?", ["12", "twelve"], "aruvi_tech_handbook_ta.txt"),
    ("On which days can employees work from home?", ["Wednesday"], "aruvi_tech_handbook_ta.txt"),
    ("How long is the warranty on the water purifier?", ["18", "eighteen"], "nila_aquapure_manual_en.txt"),
    ("What does a blinking red light mean on the purifier?", ["filter"], "nila_aquapure_manual_en.txt"),
    ("Who is the chief executive of Aruvi Tech?", None, None),
]
SPOKEN_TA = ["ta01", "ta04", "ta06", "ta10", "en01", "en04", "en07", "en08", "no03"]
SPOKEN_EN = [0, 3]


def speech(base: str, text: str, voice: str = "jaya") -> np.ndarray:
    """The 'user' voice: synthesised by the server's own TTS, then heard at 16 kHz."""
    r = httpx.get(f"{base}/api/tts", params={"voice": voice, "text": text}, timeout=120)
    r.raise_for_status()
    wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
    n = int(wav.size * SR / sr)
    wav = np.interp(np.linspace(0, wav.size - 1, n), np.arange(wav.size), wav).astype(np.float32)
    return wav / max(1e-6, np.abs(wav).max()) * 0.8


TEST_NAMES = {p.name for p in EVAL.glob("*.txt")} | {p.name for p in (EVAL / "formats").iterdir()}


def remove_test_files(base: str) -> None:
    """Delete only the files this test uploads. The knowledge base is shared and live:
    whatever else is in it belongs to someone and must be left alone."""
    for d in httpx.get(f"{base}/api/docs", timeout=30).json()["documents"]:
        if d["name"] in TEST_NAMES:
            httpx.delete(f"{base}/api/docs/{d['doc_id']}", timeout=60)


class Asker(Caller):
    async def turn(self, send) -> dict:
        """Run one turn; returns the heard question, the spoken answer and the sources."""
        mark = len(self.events)
        await send()
        done = await self.wait(lambda m: m["type"] == "turn_end", 90)
        ev = self.events[mark:]
        heard = next((e["text"] for e in ev if e["type"] == "user_final" and e["text"]), "")
        answer = " ".join(e["text"] for e in ev if e["type"] == "audio" and e["text"])
        src = next((e for e in ev if e["type"] == "sources"), {"items": [], "declined": False})
        met = next((e for e in ev if e["type"] == "metrics"), {})
        await self.settle()
        return {"done": done, "heard": heard, "answer": answer, "sources": [s["doc"] for s in src["items"]],
                "declined": src.get("declined", False), "metrics": met}

    def log(self, msg: str) -> None:      # keep the transcript quiet; results are printed per turn
        pass


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8200")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--typed-only", action="store_true", help="upload, the 23 typed Tamil questions, clean up")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    wsurl = base.replace("https://", "wss://").replace("http://", "ws://") + "/ws"
    results: dict[str, str] = {}
    lat: dict[str, list[float]] = {"typed": [], "spoken": []}

    others = {d["name"] for d in httpx.get(f"{base}/api/docs", timeout=30).json()["documents"]} - TEST_NAMES
    if others:
        print(f"note: the knowledge base already holds {sorted(others)}; they stay, and make the test harder")
    # 1 ---------------------------------------------------------------- upload
    files = [("files", (p.name, p.read_bytes(), "text/plain")) for p in sorted(EVAL.glob("*.txt"))]
    up = httpx.post(f"{base}/api/docs", files=files, timeout=300).json()
    print("upload:", [(r.get("name"), r.get("passages"), r.get("language"), r.get("error")) for r in up["results"]])
    results["1 both files indexed"] = "PASS" if len([r for r in up["results"] if not r.get("error")]) == 2 else "FAIL"
    bad = httpx.post(f"{base}/api/docs", files=[("files", ("notes.exe", b"MZ....", "application/octet-stream"))], timeout=60).json()
    results["1 unsupported file type rejected"] = "PASS" if bad["results"][0].get("error") else "FAIL"

    async with websockets.connect(wsurl, max_size=None) as ws:
        c = Asker(ws)
        tasks = [asyncio.create_task(c.mic_loop()), asyncio.create_task(c.recv_loop())]
        await ws.send(json.dumps({"type": "start"}))
        await asyncio.sleep(0.5)

        async def typed(text):
            return await c.turn(lambda: ws.send(json.dumps({"type": "text", "text": text})))

        async def spoken(wav):
            async def go():
                c.speak(wav)
            return await c.turn(go)

        def in_language(text, lang):
            ta = sum("\u0b80" <= ch <= "\u0bff" for ch in text)
            la = sum(ch.isascii() and ch.isalpha() for ch in text)
            return (ta >= 0.7 * (ta + la)) if lang == "ta" else (la >= 0.7 * (ta + la))

        def judge(r, accept, doc, refusal, lang="ta"):
            if accept is None:
                return refusal in r["answer"]
            return any(a.lower() in r["answer"].lower() for a in accept) and in_language(r["answer"], lang)

        # 2 ------------------------------------------------------------ typed Tamil
        print("\n== typed Tamil questions")
        score = {"ta": 0, "en": 0, "no": 0}
        src_ok = 0
        for q in SPEC["questions"]:
            await ws.send(json.dumps({"type": "reset"}))
            r = await typed(q["q"])
            kind = "no" if q["doc"] is None else ("ta" if q["doc"].endswith("_ta.txt") else "en")
            ok = judge(r, None if kind == "no" else q["accept"], q["doc"], SPEC["refusal_marker"])
            score[kind] += ok
            src_ok += kind != "no" and bool(r["sources"]) and r["sources"][0] == q["doc"]
            lat["typed"].append(r["metrics"].get("first_audio_ms", 0))
            print(f"  {q['id']} {'OK  ' if ok else 'MISS'} {r['answer'][:110]!r}  src={r['sources'][:1]}")
        results["2 typed, Tamil file"] = f"{score['ta']}/10"
        results["2 typed, English file"] = f"{score['en']}/10"
        results["2 typed, declines when absent"] = f"{score['no']}/3"
        results["2 top source is the right file"] = f"{src_ok}/20"

        if args.typed_only:
            await ws.send(json.dumps({"type": "stop"}))
            for t in tasks:
                t.cancel()
            remove_test_files(base)
            for k, v in results.items():
                print(f"  {v:>6}  {k}")
            return

        # 2b ----------------------------------------------------------- follow-up question
        await ws.send(json.dumps({"type": "reset"}))
        await typed("தண்ணீர் சுத்திகரிப்பானுக்கு உத்தரவாதம் எத்தனை மாதம்?")
        r = await typed("அது முடிந்த பிறகு என்ன செய்யலாம்?")
        ok = any(a in r["answer"] for a in ["பராமரிப்பு", "தொள்ளாயிரத்து", "2,999"])
        print(f"\n== follow-up: {'OK  ' if ok else 'MISS'} {r['answer'][:130]!r}")
        results["2 follow-up question uses the conversation"] = "PASS" if ok else "FAIL"

        # 3 ------------------------------------------------------------ spoken Tamil
        print("\n== spoken Tamil questions (synthetic voice -> Whisper)")
        byid = {q["id"]: q for q in SPEC["questions"]}
        good = 0
        for qid in SPOKEN_TA:
            q = byid[qid]
            await ws.send(json.dumps({"type": "reset"}))
            r = await spoken(speech(base, q["q"]))
            ok = judge(r, None if q["doc"] is None else q["accept"], q["doc"], SPEC["refusal_marker"])
            good += ok
            lat["spoken"].append(r["metrics"].get("speech_end_to_audio_ms", 0))
            print(f"  {qid} {'OK  ' if ok else 'MISS'} heard={r['heard'][:60]!r}\n        answer={r['answer'][:110]!r}")
        results["3 spoken Tamil"] = f"{good}/{len(SPOKEN_TA)}"

        # 4 ------------------------------------------------------------ English mode
        print("\n== English mode")
        await ws.send(json.dumps({"type": "lang", "name": "en"}))
        good = 0
        for text, accept, doc in ENGLISH:
            await ws.send(json.dumps({"type": "reset"}))
            r = await typed(text)
            ok = judge(r, accept, doc, REFUSAL_EN, "en")
            good += ok
            print(f"  typed  {'OK  ' if ok else 'MISS'} {text[:44]!r} -> {r['answer'][:100]!r}")
        results["4 typed English"] = f"{good}/{len(ENGLISH)}"
        good = 0
        for i in SPOKEN_EN:
            text, accept, doc = ENGLISH[i]
            await ws.send(json.dumps({"type": "reset"}))
            r = await spoken(speech(base, text))
            ok = judge(r, accept, doc, REFUSAL_EN, "en")
            good += ok
            print(f"  spoken {'OK  ' if ok else 'MISS'} heard={r['heard'][:60]!r} -> {r['answer'][:90]!r}")
        results["4 spoken English"] = f"{good}/{len(SPOKEN_EN)}"
        await ws.send(json.dumps({"type": "lang", "name": "ta"}))

        # 4b ----------------------------------------------------------- Word and PDF files
        print("\n== Word and PDF files")
        remove_test_files(base)                      # only this test's own files, never anyone else's
        fmt = sorted((EVAL / "formats").iterdir())
        up = httpx.post(f"{base}/api/docs", files=[("files", (p.name, p.read_bytes(), "application/octet-stream")) for p in fmt],
                        timeout=300).json()
        print("  upload:", [(r.get("name"), r.get("passages"), r.get("language"), r.get("error")) for r in up["results"]])
        byid = {q["id"]: q for q in SPEC["questions"]}
        good, total = 0, 0
        for qid, want in (("ta04", "aruvi_handbook_ta"), ("ta09", "aruvi_handbook_ta"), ("en06", "nila_manual_en.pdf"), ("en08", "nila_manual_en.pdf")):
            await ws.send(json.dumps({"type": "reset"}))
            r = await typed(byid[qid]["q"])
            ok = judge(r, byid[qid]["accept"], None, SPEC["refusal_marker"]) and bool(r["sources"]) and r["sources"][0].startswith(want)
            good += ok
            total += 1
            print(f"  {qid} {'OK  ' if ok else 'MISS'} {r['answer'][:100]!r} src={r['sources'][:1]}")
        results["4 answers from Word and PDF uploads"] = f"{good}/{total}"
        remove_test_files(base)
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.sleep(0.2)
        for t in tasks:
            t.cancel()

    # 5 ---------------------------------------------------------------- clean up
    if not args.keep:
        remove_test_files(base)
        left = {d["name"] for d in httpx.get(f"{base}/api/docs", timeout=30).json()["documents"]}
        results["5 test files removed, other documents untouched"] = (
            "PASS" if not (left & TEST_NAMES) and others <= left else "FAIL")

    med = lambda v: sorted(v)[len(v) // 2] if v else 0     # noqa: E731
    print("\n=== RESULTS")
    for k, v in results.items():
        print(f"  {v:>6}  {k}")
    print(f"  typed: question -> first audio, median {med(lat['typed']):.0f} ms")
    print(f"  spoken: speech end -> first audio, median {med(lat['spoken']):.0f} ms, worst {max(lat['spoken'] or [0]):.0f} ms")
    (ROOT / "reports" / "rag-e2e.json").write_text(json.dumps({"results": results, "latency": lat}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
