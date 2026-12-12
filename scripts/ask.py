"""Ask the live bot typed questions and print answer, sources and timings.

    .venv/bin/python scripts/ask.py [--lang ta|en] [--base ws://127.0.0.1:8200/ws] "question" ["question" ...]
"""
from __future__ import annotations

import argparse
import asyncio
import json

import websockets


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="+")
    ap.add_argument("--lang", default="ta")
    ap.add_argument("--base", default="ws://127.0.0.1:8200/ws")
    ap.add_argument("--keep-history", action="store_true")
    args = ap.parse_args()
    async with websockets.connect(args.base, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start"}))
        await ws.send(json.dumps({"type": "lang", "name": args.lang}))
        for q in args.questions:
            if not args.keep_history:
                await ws.send(json.dumps({"type": "reset"}))
            await ws.send(json.dumps({"type": "text", "text": q}))
            ans, src, met = [], [], {}
            while True:
                m = await asyncio.wait_for(ws.recv(), 90)
                if isinstance(m, bytes):
                    continue
                m = json.loads(m)
                if m["type"] == "audio":
                    if m["text"]:
                        ans.append(m["text"])
                    for ev in ("start", "end"):          # pretend the audio played
                        await ws.send(json.dumps({"type": "playback", "turn": m["turn"], "id": m["id"], "event": ev}))
                elif m["type"] == "sources":
                    src = [f"{s['heading'][:36]} ({s['match']})" for s in m["items"]]
                elif m["type"] == "metrics":
                    met = m
                elif m["type"] == "turn_end":
                    break
            print(f"Q: {q}\n   A: {' '.join(ans)[:300]}\n   looked in: {src}\n   check: {met.get('checked')} ({met.get('check_ms')} ms){', second attempt' if met.get('second_attempt') else ''}{', readers ' + str(met['readers']) if met.get('readers') else ''}\n   search {met.get('search_ms')} ms"
                  f" (translate {met.get('translate_ms')}), first audio {met.get('first_audio_ms')} ms\n")
        await ws.send(json.dumps({"type": "lang", "name": "ta"}))


if __name__ == "__main__":
    asyncio.run(main())
