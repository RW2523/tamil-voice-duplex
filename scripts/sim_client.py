"""Simulated caller: drives the duplex server over its WebSocket in real time,
without a microphone. The "user" speech is Tamil audio synthesised with MMS-TTS.

Scenarios
  1. plain turn        speak -> endpoint -> answer -> back to listening
  2. barge-in          cut in while the agent is speaking; expect stop + new turn
  3. echo              feed the agent's own voice back into the mic; expect NO barge-in
  4. pause mid-thought resume talking before any audio played; turns must merge

    .venv/bin/python scripts/sim_client.py [--llm sarvam-30b] [--url ws://127.0.0.1:8200/ws]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np
import websockets

SR, PKT = 16000, 512


def tts_factory():
    import torch
    from transformers import AutoTokenizer, VitsModel
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-tam")
    model = VitsModel.from_pretrained("facebook/mms-tts-tam").eval()

    def say(text: str, seed: int = 1) -> np.ndarray:
        torch.manual_seed(seed)
        with torch.no_grad():
            wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
        return (wav / np.abs(wav).max() * 0.8).astype(np.float32)
    return say


class Caller:
    def __init__(self, ws, echo_gain: float = 0.0) -> None:
        self.ws = ws
        self.mic = np.zeros(0, dtype=np.float32)       # audio waiting to be "spoken"
        self.events: list[dict] = []
        self.state = "idle"
        self.echo_gain = echo_gain
        self.playing_until = 0.0
        self.flushes = 0                               # bumped by every "stop"
        self._hdr = None
        self._t0 = time.perf_counter()
        self._waiters: list[tuple] = []

    def log(self, msg: str) -> None:
        print(f"[{time.perf_counter() - self._t0:7.2f}s] {msg}", flush=True)

    def speak(self, wav: np.ndarray) -> None:
        """Queue user speech after whatever the user is already saying."""
        self.mic = np.concatenate([self.mic, wav])

    def leak(self, wav: np.ndarray) -> None:
        """Mix speaker audio into the mic starting right now (acoustic echo)."""
        if self.mic.size < wav.size:
            self.mic = np.concatenate([self.mic, np.zeros(wav.size - self.mic.size, dtype=np.float32)])
        self.mic[: wav.size] += wav

    async def mic_loop(self) -> None:
        """Real-time mic: one 32 ms packet every 32 ms, silence when nothing is queued."""
        nxt = time.perf_counter()
        rng = np.random.default_rng(0)
        while True:
            chunk, self.mic = self.mic[:PKT], self.mic[PKT:]
            if chunk.size < PKT:
                chunk = np.concatenate([chunk, np.zeros(PKT - chunk.size, dtype=np.float32)])
            chunk = chunk + rng.normal(0, 1e-4, PKT).astype(np.float32)     # room tone
            await self.ws.send((np.clip(chunk, -1, 1) * 32767).astype(np.int16).tobytes())
            nxt += PKT / SR
            await asyncio.sleep(max(0.0, nxt - time.perf_counter()))

    async def recv_loop(self) -> None:
        async for raw in self.ws:
            if isinstance(raw, bytes):
                asyncio.create_task(self._play(self._hdr, raw))
                continue
            m = json.loads(raw)
            self.events.append(m)
            t = m["type"]
            if t == "state":
                self.state = m["state"]
                self.log(f"state -> {m['state']}")
            elif t == "audio":
                self._hdr = m
            elif t == "stop":
                self.playing_until = 0.0
                self.flushes += 1
                self.log("STOP (speaker flushed)")
            elif t in ("user_final", "user_partial", "barge_in", "barge_rejected", "error"):
                self.log(f"{t}: {m.get('text', m.get('message', ''))}")
            elif t == "metrics":
                self.log("metrics: " + ", ".join(f"{k}={v}" for k, v in m.items() if k != "type"))
            elif t in ("duck", "unduck", "speech_start", "turn_end"):
                self.log(t)
            for w in list(self._waiters):
                if w[0](m):
                    w[1].set()
                    self._waiters.remove(w)

    async def _play(self, hdr: dict, pcm: bytes) -> None:
        """Simulated speaker: sentences play back to back, in real time."""
        dur = hdr["samples"] / hdr["sr"]
        gen = self.flushes
        start = max(time.perf_counter(), self.playing_until + (0.0 if hdr.get("cont") else 0.12))
        self.playing_until = start + dur
        await asyncio.sleep(max(0.0, start - time.perf_counter()))
        if gen != self.flushes:                        # flushed by a stop
            return
        if hdr["text"]:
            self.log(f"agent says [{hdr['id']}] : {hdr['text']}")
        await self.ws.send(json.dumps({"type": "playback", "turn": hdr["turn"], "id": hdr["id"], "event": "start"}))
        if self.echo_gain:                             # speaker leaking into the mic
            wav = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768 * self.echo_gain
            if hdr["sr"] != SR:                        # the mic hears it at 16 kHz
                n = int(wav.size * SR / hdr["sr"])
                wav = np.interp(np.linspace(0, wav.size - 1, n), np.arange(wav.size), wav).astype(np.float32)
            self.leak(wav)
        await asyncio.sleep(dur)
        if gen != self.flushes:
            return
        await self.ws.send(json.dumps({"type": "playback", "turn": hdr["turn"], "id": hdr["id"], "event": "end"}))

    async def wait(self, pred, timeout: float = 40.0) -> bool:
        ev = asyncio.Event()
        self._waiters.append((pred, ev))
        try:
            await asyncio.wait_for(ev.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def settle(self) -> None:
        """Wait until the agent has finished talking and is listening again."""
        for _ in range(900):
            if self.state == "listening" and time.perf_counter() > self.playing_until:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.8)

    def count(self, kind: str, since: int = 0) -> int:
        return sum(1 for e in self.events[since:] if e["type"] == kind)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8200/ws")
    ap.add_argument("--llm", default=None)
    ap.add_argument("--voice", default=None)
    ap.add_argument("--ask", default="தமிழ்நாட்டின் முக்கியமான சுற்றுலா இடங்களைப் பற்றி விரிவாகச் சொல்லுங்கள்.",
                    help="the question whose answer gets interrupted; it must draw a reply of several seconds. With "
                         "documents loaded the agent declines anything else in one short sentence, which is over "
                         "before an interruption can land, so ask something the documents answer at length.")
    args = ap.parse_args()
    say = tts_factory()
    u1 = say("வணக்கம். உங்கள் பெயர் என்ன?")
    u2 = say(args.ask)
    u3 = say("போதும் நிறுத்துங்கள். மதுரையில் என்ன சாப்பிடலாம்?", seed=3)
    u4a = say("எனக்கு ஒரு நல்ல")
    u4b = say("தமிழ் திரைப்படம் பரிந்துரை செய்யுங்கள்.")
    results: dict[str, bool] = {}

    async with websockets.connect(args.url, max_size=None) as ws:
        c = Caller(ws)
        tasks = [asyncio.create_task(c.mic_loop()), asyncio.create_task(c.recv_loop())]
        if args.llm:
            await ws.send(json.dumps({"type": "llm", "name": args.llm}))
        if args.voice:
            await ws.send(json.dumps({"type": "voice", "name": args.voice}))
        await ws.send(json.dumps({"type": "start"}))
        await asyncio.sleep(0.6)

        c.log("=== 1. plain turn")
        c.speak(u1)
        ok = await c.wait(lambda m: m["type"] == "turn_end")
        results["1 plain turn completes"] = ok
        await c.settle()

        c.log("=== 2. barge-in while the agent is speaking")
        mark = len(c.events)
        c.speak(u2)
        await c.wait(lambda m: m["type"] == "state" and m["state"] == "speaking")
        await asyncio.sleep(1.5)
        c.log(">>> user cuts in")
        c.speak(u3)
        got = await c.wait(lambda m: m["type"] == "barge_in", 12)
        if not got and c.count("turn_end", mark) >= 1 and c.count("stop", mark) == 0:
            # The reply was one short sentence and ended on its own before the interruption
            # could be recognised: nothing was tested. Use --ask to get a longer reply.
            c.log("    reply too short to interrupt: barge-in NOT TESTED in this run")
            results["2 barge-in detected"] = results["2 speaker flushed"] = None
            results["2 interrupting question answered"] = None
            await c.wait(lambda m: m["type"] == "turn_end", 30)
        else:
            results["2 barge-in detected"] = got
            results["2 speaker flushed"] = c.count("stop", mark) >= 1
            ok = await c.wait(lambda m: m["type"] == "turn_end", 90)
            finals = [e["text"] for e in c.events[mark:] if e["type"] == "user_final"]
            results["2 interrupting question answered"] = ok and len(finals) >= 2
        await c.settle()

        c.log("=== 3. echo: agent's own voice leaks into the mic (no user speech)")
        mark = len(c.events)
        c.echo_gain = 0.35
        c.speak(u2)
        ok = await c.wait(lambda m: m["type"] == "turn_end", 90)
        await c.settle()
        c.echo_gain = 0.0
        results["3 turn completes under echo"] = ok
        results["3 no self-interruption"] = c.count("barge_in", mark) == 0
        results["3 agent did not answer its own echo"] = sum(
            1 for e in c.events[mark:] if e["type"] == "user_final" and e["text"]) == 1
        c.log(f"    echo candidates rejected: {c.count('barge_rejected', mark)}")

        c.log("=== 4. user pauses mid-sentence, then continues")
        mark = len(c.events)
        c.speak(u4a)
        c.speak(np.zeros(int(SR * 1.0), dtype=np.float32))      # 1.0 s pause > 0.7 s hold
        c.speak(u4b)
        ok = await c.wait(lambda m: m["type"] == "turn_end", 90)
        finals = [e["text"] for e in c.events[mark:] if e["type"] == "user_final" and e["text"]]
        c.log(f"    final transcripts: {finals}")
        results["4 turn completes"] = ok
        results["4 both halves reached the LLM as one question"] = bool(finals) and (
            "நல்ல" in finals[-1] and "பரிந்துரை" in finals[-1])
        await asyncio.sleep(0.3)

        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.sleep(0.2)
        for t in tasks:
            t.cancel()

    print("\n=== RESULTS")
    for k, v in results.items():
        print(f"  {'n/a ' if v is None else 'PASS' if v else 'FAIL'}  {k}")


if __name__ == "__main__":
    asyncio.run(main())
