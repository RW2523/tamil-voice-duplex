"""Indic Parler-TTS voice server (runs in its own environment: vendor/parler-env).

Parler-TTS pins an old `transformers`, so it lives in a separate process from the
voice agent and is reached over HTTP. Audio is STREAMED: the first chunk leaves
~0.4 s after the request and generation stays ahead of playback, so a sentence
never waits for its full synthesis.

    GET  /voices                       -> the voice presets below
    POST /synthesize {text, voice}     -> raw PCM16 mono stream, rate in X-Sample-Rate
    GET  /health

    PARLER_MODEL=ai4bharat/indic-parler-tts vendor/parler-env/bin/python scripts/tts_server.py
"""
from __future__ import annotations

import os
import queue
import threading
import time

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from parler_tts import ParlerTTSForConditionalGeneration, ParlerTTSStreamer
from pydantic import BaseModel
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

MODEL_ID = os.getenv("PARLER_MODEL", "ai4bharat/indic-parler-tts")
PORT = int(os.getenv("PARLER_PORT", "8220"))
CHUNK_S = float(os.getenv("PARLER_CHUNK_S", "0.5"))
CLEAN = "The recording is of very high quality, with the speaker's voice sounding clear and very close up, with no background noise."

# Jaya and Kavitha are the model's two named Tamil speakers (Jaya is the card's
# recommended one). A named speaker keeps the same voice from sentence to sentence;
# the unnamed "generic" presets are sampled afresh and may drift between sentences.
VOICES: dict[str, dict] = {
    "jaya": {"label": "Jaya — warm, conversational (recommended)",
             "description": f"Jaya speaks in a warm, friendly, conversational tone at a moderate pace with a balanced pitch. {CLEAN}"},
    "jaya-expressive": {"label": "Jaya — lively, expressive",
                        "description": f"Jaya speaks in a cheerful, animated and very expressive tone at a slightly fast pace. {CLEAN}"},
    "jaya-calm": {"label": "Jaya — calm, slow",
                  "description": f"Jaya speaks slowly in a calm, soothing, slightly low-pitched voice with gentle expression. {CLEAN}"},
    "jaya-fast": {"label": "Jaya — brisk",
                  "description": f"Jaya speaks at a fast pace in a clear, energetic, slightly expressive tone. {CLEAN}"},
    "kavitha": {"label": "Kavitha — clear, neutral",
                "description": f"Kavitha speaks in a clear, natural, slightly expressive tone at a moderate pace with a balanced pitch. {CLEAN}"},
    "male-generic": {"label": "Male voice — experimental (may vary between sentences)",
                     "description": f"A male speaker with a low-pitched voice speaks in a calm, natural, slightly expressive tone at a moderate pace. {CLEAN}"},
}
DEFAULT_VOICE = "jaya"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
if device == "cuda":
    # Set the GPU up BEFORE the weights are read. Reading 4 GB of weights uses up every free
    # block of memory of 2 MB and more, and the GPU driver needs such blocks for a new
    # context: started the other way round, this server failed with "CUDA error: out of
    # memory" while 30 GB was free (twelve restarts in a row on 2026-12-08). Measured
    # 2026-12-11: weights first failed 6 times of 6, context first worked 4 of 4.
    torch.zeros(1, device="cuda")
model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
prompt_tok = AutoTokenizer.from_pretrained(MODEL_ID)
try:                                    # Indic Parler uses a separate tokenizer for the description
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
except Exception:
    desc_tok = prompt_tok
SR = int(model.config.sampling_rate)
FRAME_RATE = model.audio_encoder.config.frame_rate
# Every sentence is generated on ONE thread that lives as long as the server. A thread per
# sentence, as before, left about 10 MB behind each time (PyTorch and CUDA keep state per
# thread): 2.2 GB after a start, 14 GB and killed after some 1,100 sentences. Measured over
# 40 sentences: a thread each +0.42 GB, one thread +0.02 GB.
work: "queue.Queue[tuple]" = queue.Queue()


def _generator() -> None:
    while True:
        run, done = work.get()
        try:
            run()
        except Exception as exc:                # the request has already been told (stream ended)
            print(f"generation failed: {exc}", flush=True)
        finally:
            done.set()


generator = threading.Thread(target=_generator, daemon=True, name="generator")
generator.start()
_desc_cache: dict[str, object] = {}


def describe(voice: str):
    if voice not in _desc_cache:
        _desc_cache[voice] = desc_tok(VOICES[voice]["description"], return_tensors="pt").to(device)
    return _desc_cache[voice]


class Cancelled(StoppingCriteria):
    def __init__(self) -> None:
        self.event = threading.Event()

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.event.is_set()


class Req(BaseModel):
    text: str
    voice: str = DEFAULT_VOICE


def pcm_stream(text: str, voice: str):
    """Yields PCM16 chunks while the model is still generating."""
    cancel = Cancelled()
    streamer = ParlerTTSStreamer(model, device=device, play_steps=int(FRAME_RATE * CHUNK_S))
    d = describe(voice)
    p = prompt_tok(text, return_tensors="pt").to(device)
    # The model samples, and now and then it stops early (dropped words) or rambles on
    # past the text. Bound the length by what the text can plausibly take to say.
    n = len(text)
    lo = max(10, int(FRAME_RATE * 0.04 * n))
    hi = int(FRAME_RATE * (2.5 + 0.16 * n))

    def run() -> None:
        if cancel.event.is_set():               # given up on while it waited its turn
            streamer.end()
            return
        with torch.no_grad():
            try:
                model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                               prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
                               streamer=streamer, min_new_tokens=lo, max_new_tokens=hi,
                               stopping_criteria=StoppingCriteriaList([cancel]))
            except Exception:
                streamer.end()
                raise
            finally:
                # Sentences of every length leave PyTorch holding ever more cached GPU memory
                # (it reached 15 GB after five hours of use); hand it back after each one.
                if device == "cuda":
                    torch.cuda.empty_cache()

    done = threading.Event()
    work.put((run, done))
    try:
        for chunk in streamer:
            if chunk.size:
                yield (np.clip(chunk, -1, 1) * 32767).astype(np.int16).tobytes()
    finally:
        cancel.event.set()              # client went away (barge-in): stop generating now
        # (An abandoned stream can be cleaned up from the generating thread itself; there is
        # nothing to wait for then.)
        if threading.current_thread() is not generator:
            done.wait(timeout=30)


app = FastAPI()


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True, "model": MODEL_ID, "sample_rate": SR, "device": device})


@app.get("/voices")
def voices() -> JSONResponse:
    return JSONResponse({"model": MODEL_ID, "sample_rate": SR, "default": DEFAULT_VOICE,
                         "voices": [{"id": k, **v} for k, v in VOICES.items()]})


@app.post("/synthesize")
def synthesize(req: Req) -> StreamingResponse:
    if req.voice not in VOICES:
        raise HTTPException(404, f"unknown voice {req.voice!r}")
    text = req.text.strip()[:600]
    if not text:
        raise HTTPException(400, "empty text")
    return StreamingResponse(pcm_stream(text, req.voice), media_type="application/octet-stream",
                             headers={"X-Sample-Rate": str(SR)})


if __name__ == "__main__":
    t = time.perf_counter()                         # warm-up: first generation initialises CUDA kernels
    for _ in pcm_stream("வணக்கம்.", DEFAULT_VOICE):
        pass
    print(f"warm-up {time.perf_counter() - t:.1f}s; serving {MODEL_ID} at {SR} Hz on :{PORT}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
