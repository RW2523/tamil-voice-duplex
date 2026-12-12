"""Things that must not take the live server down or leave a caller stuck.

Runs against the running server and changes nothing in the knowledge base: the two files it
uploads are ones the server must refuse.

    .venv/bin/python scripts/fault_check.py [--base http://127.0.0.1:8200]

  1. health reports every part it depends on
  2. malformed, oversized and too-fast websocket input is ignored and the caller is still answered
  3. a question far over the length limit is cut, not processed whole
  4. the answering model unreachable: the caller HEARS an apology and can ask again
  5. a damaged PDF and a Word file that unpacks to gigabytes are refused
  6. two voice samples at once: the second is told to wait
  7. six callers at once all get an answer
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import time
import zipfile

import httpx
import websockets

QUESTION = {"ta": "நந்தினி யாருடைய மனைவி?", "en": "Whose wife is Nandini?"}
results: list[tuple[str, bool, str]] = []


def note(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{' — ' + detail if detail else ''}", flush=True)


async def turn(ws, text: str, timeout: float = 90.0) -> dict:
    """Types one question; returns what came back: the spoken text, errors shown, timings."""
    await ws.send(json.dumps({"type": "text", "text": text}))
    said, errors, metrics, heard, t0 = [], [], {}, None, time.perf_counter()
    while True:
        m = await asyncio.wait_for(ws.recv(), timeout)
        if isinstance(m, bytes):
            continue
        m = json.loads(m)
        if m["type"] == "user_final":
            heard = m["text"]
        elif m["type"] == "audio":
            if m["text"]:
                said.append(m["text"])
            for ev in ("start", "end"):
                await ws.send(json.dumps({"type": "playback", "turn": m["turn"], "id": m["id"], "event": ev}))
        elif m["type"] == "error":
            errors.append(m["message"])
        elif m["type"] == "metrics":
            metrics = m
        elif m["type"] == "turn_end":
            return {"said": " ".join(said), "errors": errors, "metrics": metrics, "heard": heard,
                    "seconds": time.perf_counter() - t0}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8200")
    args = ap.parse_args()
    wsurl = args.base.replace("http", "ws", 1) + "/ws"
    async with httpx.AsyncClient(base_url=args.base, timeout=120) as http:
        before = (await http.get("/api/docs")).json()

        h = await http.get("/api/health")
        d = h.json()
        note("health lists its parts", h.status_code == 200 and all(k in d for k in ("llm", "translator", "voice", "sessions")),
             json.dumps(d))

        async with websockets.connect(wsurl, max_size=None) as ws:
            await ws.send(json.dumps({"type": "start"}))
            await ws.send(json.dumps({"type": "lang", "name": "ta"}))
            for junk in ("not json", "[1, 2, 3]", '"text"', json.dumps({"type": "playback", "turn": "x", "id": None}),
                         json.dumps({"type": "voice", "name": {"a": 1}}), json.dumps({"type": "nonsense"})):
                await ws.send(junk)
            await ws.send(b"\x01")                              # odd length
            await ws.send(b"\x00" * 200_000)                    # far larger than a microphone packet
            for _ in range(40):                                 # a minute of audio in an instant
                await ws.send(b"\x00" * 48_000)
            r = await turn(ws, QUESTION["ta"])
            note("answers after malformed and flooding input", bool(r["said"]), r["said"][:80])

            r = await turn(ws, "நந்தினி யார்? " + "அ" * 20_000)
            note("an over-long question is cut", r["heard"] is not None and len(r["heard"]) <= 500 and r["seconds"] < 30,
                 f"{len(r['heard'] or '')} characters kept, {r['seconds']:.1f} s")

            await ws.send(json.dumps({"type": "llm", "name": "sarvam-105b"}))   # a model server that is not running
            r = await turn(ws, QUESTION["ta"])
            spoken_apology = "மன்னிக்கவும்" in r["said"] and "ஆவணங்களில்" not in r["said"]
            note("model unreachable: an apology is spoken", spoken_apology and bool(r["errors"]),
                 f"said {r['said'][:60]!r}; shown {r['errors'][:1]}")
            await ws.send(json.dumps({"type": "llm", "name": d.get("default_llm", "sarvam-30b")}))
            r = await turn(ws, QUESTION["ta"])
            note("and the next question is answered", bool(r["said"]) and "ஆவணங்களில்" not in r["said"], r["said"][:80])

        bomb = io.BytesIO()
        with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("word/document.xml", b"\x00" * (150 * 1024 * 1024))
        up = await http.post("/api/docs", files=[("files", ("fault_check_damaged.pdf", b"%PDF-1.4 not a pdf", "application/pdf")),
                                                 ("files", ("fault_check_bomb.docx", bomb.getvalue(), "application/octet-stream"))])
        res = up.json().get("results", [])
        note("damaged PDF and exploding Word file refused", len(res) == 2 and all("error" in x for x in res),
             "; ".join(x.get("error", "ACCEPTED") for x in res))

        async def sample():
            return (await http.get("/api/tts", params={"text": "வணக்கம், இது ஒரு குரல் மாதிரி.", "voice": "jaya"})).status_code
        codes = sorted(await asyncio.gather(sample(), sample(), sample()))
        note("voice samples do not pile up", codes[0] == 200 and 429 in codes, str(codes))

        async def caller(i: int) -> dict:
            lang = "ta" if i % 2 == 0 else "en"
            async with websockets.connect(wsurl, max_size=None) as ws:
                await ws.send(json.dumps({"type": "start"}))
                await ws.send(json.dumps({"type": "lang", "name": lang}))
                return await turn(ws, QUESTION[lang], 120)
        t0 = time.perf_counter()
        got = await asyncio.gather(*(caller(i) for i in range(6)), return_exceptions=True)
        good = [g for g in got if isinstance(g, dict) and g["said"]]
        firsts = sorted(g["metrics"].get("first_audio_ms", 0) for g in good)
        note("six callers at once are all answered", len(good) == 6,
             f"{len(good)}/6 in {time.perf_counter() - t0:.1f} s; first audio {firsts[0]:.0f}–{firsts[-1]:.0f} ms" if good else str(got)[:200])

        h = (await http.get("/api/health")).json()
        after = (await http.get("/api/docs")).json()
        same = [(x["name"], x["passages"]) for x in before["documents"]] == [(x["name"], x["passages"]) for x in after["documents"]]
        note("knowledge base unchanged, no caller left connected", same and h["connected"] == 0,
             f"{after['passages']} passages; connected {h['connected']}")
    bad = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(bad)} of {len(results)} checks passed" + (f"; FAILED: {bad}" if bad else ""))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    asyncio.run(main())
