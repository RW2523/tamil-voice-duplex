"""Book questions through the LIVE server, typed or spoken (data/book_eval), one fresh
conversation per question. It only asks: nothing is uploaded or removed.

    .venv/bin/python scripts/book_live.py --typed 20              the first 20 questions, typed
    .venv/bin/python scripts/book_live.py --spoken 20             the same, spoken (the server's own voice -> the recogniser)
    .venv/bin/python scripts/book_live.py --spoken 20 --set unseen

For a spoken question it also says whether the recogniser heard it word for word, so that
a wrong answer can be told from a misheard question.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rag_e2e import Asker, speech                      # noqa: E402

FILES = {"seen": "ponniyin_selvan.json", "unseen": "ponniyin_selvan_unseen.json"}
REFUSAL = "ஆவணங்களில் இல்லை"


def same_words(a: str, b: str) -> bool:
    plain = lambda t: "".join(ch for ch in t if "஀" <= ch <= "௿")     # noqa: E731
    return plain(a) == plain(b)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8200")
    ap.add_argument("--set", choices=sorted(FILES), default="seen")
    ap.add_argument("--typed", type=int, default=0)
    ap.add_argument("--spoken", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args()
    base = args.base.rstrip("/")
    wsurl = base.replace("https://", "wss://").replace("http://", "ws://") + "/ws"
    spec = json.loads((ROOT / "data" / "book_eval" / FILES[args.set]).read_text(encoding="utf-8"))
    answerable = [q for q in spec["questions"] if q["gold"]][args.skip:]
    for mode, n in (("typed", args.typed), ("spoken", args.spoken)):
        if not n:
            continue
        right = declined = heard_ok = 0
        first: list[float] = []
        for q in answerable[:n]:
            wav = await asyncio.to_thread(speech, base, q["ta"]) if mode == "spoken" else None
            async with websockets.connect(wsurl, max_size=None) as ws:
                c = Asker(ws)
                tasks = [asyncio.create_task(c.mic_loop()), asyncio.create_task(c.recv_loop())]
                await ws.send(json.dumps({"type": "start"}))
                await asyncio.sleep(0.5)
                if mode == "typed":
                    r = await c.turn(lambda: ws.send(json.dumps({"type": "text", "text": q["ta"]})))
                else:
                    async def go():
                        c.speak(wav)
                    r = await c.turn(go)
                for t in tasks:
                    t.cancel()
            said_no = REFUSAL in r["answer"] or r["declined"]
            ok = any(x in r["answer"] for x in q["accept"]) and not said_no
            right += ok
            declined += said_no
            ms = r["metrics"].get("speech_end_to_audio_ms" if mode == "spoken" else "first_audio_ms")
            if ms:
                first.append(ms)
            note = ""
            if mode == "spoken":
                exact = same_words(r["heard"], q["ta"])
                heard_ok += exact
                note = "" if exact else f"\n        heard: {r['heard']}"
            print(f"  {'OK  ' if ok else 'DECL' if said_no else 'MISS'} {q['id']} {q['ta']}{note}\n        -> {r['answer'][:130]}", flush=True)
        first.sort()
        print(f"{mode}, {args.set} set: {right} of {n} right, {declined} declined, {n - right - declined} wrong"
              + (f"; heard word for word {heard_ok} of {n}" if mode == "spoken" else "")
              + (f"; first audio median {first[len(first) // 2]:.0f} ms" if first else ""))


if __name__ == "__main__":
    asyncio.run(main())
