"""Model seams: one protocol per stage, a dependable floor under every upgrade
(EchoMind's rule: "one seam per component, first-party floor under every
third-party upgrade").

  ASR  floor: Whisper large-v3            upgrade: NVIDIA Nemotron 3.5 Transcribe (vLLM)
  LLM         any OpenAI-compatible server (llama.cpp: Sarvam 30B/105B, Agaram 2.5B)
  TTS  floor: MMS-TTS Tamil (VITS)        upgrade: Indic Parler-TTS (separate voice server)
  VAD         Silero VAD (CPU)
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
import threading
from pathlib import Path
import time
from typing import AsyncIterator, Protocol

import httpx
import numpy as np

from .chunker import SentenceChunker
from .check import AnswerCheck, bare_yes_no, not_stated, own_messages, read_messages, yes_share
from .config import SCRIPT_GRAMMAR, LLMBackend, Settings, llm_backends
from .followup import (ENGLISH_ONLY, Thread, last_exchange, leans_on_conversation, name_stems, rewrite_messages,
                       unresolved)
from .glossary import (NameGlossary, annotate, document_spelling, entries_of, extract_names, name_from_translations,
                       named_by, naming_words,
                       name_alone, names_asked, only_names, plausible, respell_english, respell_tamil)
from .hearing import Hints
from .overview import HEADING as ABOUT_HEADING, SYSTEM as ABOUT_SYSTEM, WEAK_MATCH, Overviews, asks_about_document, sample
from . import book, gpu
from .book import PART_SEP
from .rag import Chunk, Hit
from .ragprompt import says_nothing, small_talk

SR = 16000
_ANNOTATED = re.compile(r"\(([\u0b80-\u0bff][\u0b80-\u0bff \-]*)\)")      # "Karikala (கரிகாலன்)" in a shown passage
log = logging.getLogger("duplex.models")


# ----------------------------------------------------------------------------- VAD
class SileroVAD:
    """Per-session streaming VAD (stateful, CPU, ~1 ms per 32 ms frame)."""

    def __init__(self) -> None:
        import torch
        from silero_vad import load_silero_vad
        self._torch = torch
        self._model = load_silero_vad()
        self._model.reset_states()

    def prob(self, frame: np.ndarray) -> float:
        with self._torch.no_grad():
            return float(self._model(self._torch.from_numpy(frame), SR).item())

    def reset(self) -> None:
        self._model.reset_states()


# ----------------------------------------------------------------------------- ASR
class ASR(Protocol):
    name: str
    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str: ...


class WhisperASR:
    def __init__(self, model_id: str, language: str = "ta") -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.name = model_id
        self._torch = torch
        self._lock = threading.Lock()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._proc = WhisperProcessor.from_pretrained(model_id)
        self._model = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=self._dtype).to(self._device).eval()
        self._language = language
        self._modernise()

    def _modernise(self) -> None:
        """Fine-tunes saved by old library versions carry a generation config with no
        language table, and `generate(language=...)` refuses them. Fill it in from
        the tokenizer (the token ids differ between Whisper generations)."""
        gc, tok = self._model.generation_config, self._proc.tokenizer
        gc.use_cache = True
        gc.max_length = None                         # every call passes max_new_tokens
        if getattr(gc, "lang_to_id", None):
            return
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
        ids = {code: tok.convert_tokens_to_ids(f"<|{code}|>") for code in LANGUAGES}
        gc.lang_to_id = {f"<|{c}|>": i for c, i in ids.items() if i is not None and i != tok.unk_token_id}
        gc.task_to_id = {t: tok.convert_tokens_to_ids(f"<|{t}|>") for t in ("transcribe", "translate")}
        gc.no_timestamps_token_id = tok.convert_tokens_to_ids("<|notimestamps|>")
        gc.is_multilingual = True
        gc.forced_decoder_ids = None
        self._model.config.forced_decoder_ids = None

    def transcribe(self, audio: np.ndarray, language: str | None = None, prompt: str | None = None,
                   hints: Hints | None = None) -> str:
        """`hints` (duplex.hearing): the names to expect. Near misses of them in what
        was written are settled against the audio."""
        if audio.size < SR // 5:
            return ""
        language = language or self._language
        feats = self._proc(audio, sampling_rate=SR, return_tensors="pt").input_features.to(self._device, self._dtype)
        extra = {}
        if prompt:                                   # words to expect, e.g. names
            extra["prompt_ids"] = self._proc.get_prompt_ids(prompt, return_tensors="pt").to(self._device)
        with self._lock, self._torch.no_grad():
            ids = self._model.generate(
                feats, language=language, task="transcribe",
                max_new_tokens=200, num_beams=1, do_sample=False,
                no_repeat_ngram_size=4, condition_on_prev_tokens=False, **extra,
            )
            text = self._proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if hints and text:
                text = self._settle(feats, language, text, hints)
        return text

    def _settle(self, feats, language: str, text: str, hints: Hints) -> str:
        """Takes the corrections `hints` offers for `text` that the audio supports: the
        corrected sentence must be nearly as likely to this model as the one it wrote.
        One more pass of the model per round, and only when something is offered."""
        text = hints.spell(text)
        refused: set[tuple[str, str]] = set()
        for _ in range(4):
            fixes = [f for f in hints.fixes(text) if (f.heard, f.put) not in refused][:6]
            if not fixes:
                break
            scores = self._logprobs(feats, language, [text] + [f.text for f in fixes])
            slack = [s - scores[0] + f.margin for s, f in zip(scores[1:], fixes)]
            refused.update((f.heard, f.put) for f, k in zip(fixes, slack) if k < 0)
            if max(slack) < 0:
                break
            text = fixes[slack.index(max(slack))].text
        return text

    def _logprobs(self, feats, language: str, texts: list[str]) -> list[float]:
        """log P(text | audio) for each text, as this model scores it."""
        torch, tok, gc = self._torch, self._proc.tokenizer, self._model.generation_config
        prefix = [gc.decoder_start_token_id, gc.lang_to_id[f"<|{language}|>"], gc.task_to_id["transcribe"],
                  gc.no_timestamps_token_id]
        seqs = [tok.encode(" " + t, add_special_tokens=False) + [gc.eos_token_id] for t in texts]
        inp = torch.full((len(seqs), len(prefix) + max(map(len, seqs)) - 1), gc.eos_token_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            inp[i, : len(prefix) + len(s) - 1] = torch.tensor(prefix + s[:-1])
        enc = self._model.get_encoder()(feats).last_hidden_state.expand(len(seqs), -1, -1)
        logp = self._model(encoder_outputs=(enc,), decoder_input_ids=inp.to(self._device)).logits.float().log_softmax(-1)
        at = len(prefix) - 1
        return [float(logp[i, at: at + len(s)].gather(1, torch.tensor(s, device=self._device)[:, None]).sum())
                for i, s in enumerate(seqs)]


class NemotronASR:
    """Nemotron 3.5 Transcribe behind vLLM's OpenAI-compatible API (offline model:
    it is called once per finished utterance, the VAD does the streaming part)."""

    def __init__(self, url: str, model: str, language_name: str = "Tamil") -> None:
        self.name = model
        self._url = url.rstrip("/")
        self._model = model
        self._client = httpx.Client(timeout=60)
        self._prompt = "Transcribe the following audio."

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        import soundfile as sf
        if audio.size < SR // 5:
            return ""
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
        b64 = base64.b64encode(buf.getvalue()).decode()
        r = self._client.post(f"{self._url}/chat/completions", json={
            "model": self._model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": self._prompt},
                {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
            ]}],
            "temperature": 0, "top_p": 1.0, "max_tokens": 512, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        r.raise_for_status()
        return (r.json()["choices"][0]["message"]["content"] or "").strip()


# ----------------------------------------------------------------------------- LLM
class StreamingLLM:
    """Streaming seam (EchoMind's `StreamingModelGateway`): yields text deltas."""

    FIRST_WORDS_S = 20.0
    GAP_S = 15.0

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5))

    async def available(self) -> bool:
        try:
            r = await self._client.get(f"{self.backend.url}/models", timeout=2)
            return r.status_code == 200
        except Exception:
            return False

    async def stream(self, messages: list[dict], temperature: float | None = None,
                     lang: str | None = None) -> AsyncIterator[str]:
        b = self.backend
        body = {"model": b.model, "messages": messages, "stream": True, "max_tokens": b.max_tokens,
                "temperature": b.temperature if temperature is None else min(temperature, b.temperature),
                **b.extra}
        if lang and b.grammar:
            body["grammar"] = SCRIPT_GRAMMAR[lang]
        # A model server that accepts the request and then says nothing (hung, or a long queue
        # in front of its one slot) must not leave the caller in silence: the first words have
        # `FIRST_WORDS_S` to arrive, each later piece `GAP_S`.
        async with asyncio.timeout(self.FIRST_WORDS_S) as limit:
            async with self._client.stream("POST", f"{b.url}/chat/completions", json=body) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta", {})
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                    piece = delta.get("content")
                    if piece:
                        limit.reschedule(None)              # no deadline while the caller holds the piece
                        yield piece
                        limit.reschedule(asyncio.get_running_loop().time() + self.GAP_S)

    async def aclose(self) -> None:
        await self._client.aclose()


# ----------------------------------------------------------------------------- TTS
class TTS(Protocol):
    name: str
    sample_rate: int
    def synthesize(self, text: str) -> np.ndarray: ...


class MMSTamilTTS:
    """facebook/mms-tts-tam (VITS). Small, fast, non-gated. CC-BY-NC 4.0."""

    def __init__(self, model_id: str = "facebook/mms-tts-tam", speaking_rate: float = 1.0) -> None:
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.name = model_id
        self._torch = torch
        self._lock = threading.Lock()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tok = AutoTokenizer.from_pretrained(model_id)
        self._model = VitsModel.from_pretrained(model_id).to(self._device).eval()
        self._model.speaking_rate = speaking_rate
        self._model.noise_scale = 0.5
        self.sample_rate = int(self._model.config.sampling_rate)

    def synthesize(self, text: str) -> np.ndarray:
        inputs = self._tok(text, return_tensors="pt")
        if inputs["input_ids"].shape[1] < 2:
            return np.zeros(0, dtype=np.float32)
        with self._lock, self._torch.no_grad():
            self._torch.manual_seed(0)
            wav = self._model(**{k: v.to(self._device) for k, v in inputs.items()}).waveform[0]
        wav = wav.float().cpu().numpy()
        peak = float(np.abs(wav).max()) if wav.size else 0.0
        return (wav / peak * 0.9).astype(np.float32) if peak > 1e-4 else wav.astype(np.float32)


class RemoteParlerTTS:
    """ai4bharat/indic-parler-tts, served by scripts/tts_server.py (its own environment).
    Streams: audio chunks arrive while the sentence is still being generated."""

    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self.name = "indic-parler-tts"
        self.sample_rate = 44100
        self.voices: list[dict] = []
        self.default = "jaya"
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=2))

    async def probe(self) -> bool:
        """Refresh the voice list; False if the voice server is not running."""
        try:
            r = await self._client.get(f"{self.url}/voices", timeout=2)
            r.raise_for_status()
            d = r.json()
            self.voices, self.default = d["voices"], d["default"]
            self.sample_rate, self.name = int(d["sample_rate"]), d["model"]
            return True
        except Exception:
            self.voices = []
            return False

    async def stream(self, text: str, voice: str) -> AsyncIterator[np.ndarray]:
        min_bytes = int(self.sample_rate * 0.3) * 2            # ship ~0.3 s at a time
        buf = b""
        async with self._client.stream("POST", f"{self.url}/synthesize",
                                       json={"text": text, "voice": voice}) as r:
            r.raise_for_status()
            async for part in r.aiter_bytes():
                buf += part
                if len(buf) >= min_bytes:
                    n = len(buf) - (len(buf) % 2)
                    yield np.frombuffer(buf[:n], dtype=np.int16).astype(np.float32) / 32768.0
                    buf = buf[n:]
        n = len(buf) - (len(buf) % 2)
        if n:
            yield np.frombuffer(buf[:n], dtype=np.int16).astype(np.float32) / 32768.0


MMS_VOICE = {"id": "mms", "label": "MMS Tamil — fastest, robotic"}


# ----------------------------------------------------------------------------- registry
def part_description(work: str, part: str, chunks: list, lang: str) -> str:
    """What one part of a book is, from its bookmarks: nothing in it is the model's."""
    label = book.contents_label(lang)
    chapters = list(dict.fromkeys(c.heading.split(PART_SEP, 1)[1] for c in chunks if PART_SEP in c.heading))
    chapters = [c for c in chapters if c != label]
    if lang == "ta":
        text = f"{work}: {part}. இது «{work}» என்ற நூலின் ஒரு பாகம்."
        if chapters:
            text += f" இந்தப் பாகத்தில் {len(chapters)} அத்தியாயங்கள் உள்ளன; முதல் அத்தியாயம் «{chapters[0]}», கடைசி அத்தியாயம் «{chapters[-1]}»."
        return text
    text = f'{work}: {part}. This is one part of the work "{work}".'
    if chapters:
        text += f' It has {len(chapters)} chapters, from "{chapters[0]}" to "{chapters[-1]}".'
    return text


class ModelHub:
    """Process-wide models, shared by all sessions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.asr: ASR | None = None
        self.asr_for: dict[str, ASR] = {}              # a recogniser tuned for one language, where there is one
        self.tts: MMSTamilTTS | None = None            # the floor: always loaded, always works
        self.parler = RemoteParlerTTS(settings.parler_url)   # the upgrade: used when it is running
        self.kb = None                                 # shared knowledge base (duplex.rag)
        self.reranker = None
        self.glossary = None                           # names per document (duplex.glossary)
        self.about = None                              # a short description per document (duplex.overview)
        self._glossing: dict[str, asyncio.Future] = {}  # Tamil -> English translations under way
        self.checker = AnswerCheck(settings.check_url, settings.check_model, json.loads(settings.check_extra or "{}"),
                                   settings.check_timeout_s) if settings.check_url else None
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(4, connect=1))

    def load(self) -> None:
        s = self.settings
        gpu.ready()                 # before any weights are read: see gpu.py
        if s.asr == "nemotron":
            self.asr = NemotronASR(s.nemotron_url, s.nemotron_model)
        else:
            self.asr = WhisperASR(s.asr_model, s.language)
            if s.asr_model_ta and s.asr_model_ta != s.asr_model:
                self.asr_for["ta"] = WhisperASR(s.asr_model_ta, "ta")
        self.tts = MMSTamilTTS(s.tts_model)
        from pathlib import Path
        from .rag import Embedder, KnowledgeBase
        self.kb = KnowledgeBase(Path(s.rag_dir), Embedder(s.embed_model))
        self.kb.book_chunks, self.kb.book_target, self.kb.book_limit = s.book_chunks, s.book_target, s.book_limit
        self.glossary = NameGlossary(Path(s.rag_dir))
        self.about = Overviews(Path(s.rag_dir))
        self.kb.embedder.query("வணக்கம்")
        from .rag import Reranker
        self.reranker = Reranker(s.rerank_model)
        self.reranker.scores([("வணக்கம்", "hello")])
        # Warm both so the first turn is not slowed by lazy CUDA initialisation.
        for asr in (self.asr, *self.asr_for.values()):
            asr.transcribe(np.zeros(SR, dtype=np.float32))
        self.tts.synthesize("வணக்கம்.")

    @property
    def asr_name(self) -> str:
        return " · ".join([self.asr.name] + [f"{lang}: {a.name}" for lang, a in self.asr_for.items()])

    async def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        language = language or self.settings.language
        asr = self.asr_for.get(language, self.asr)
        if language == "ta" and isinstance(asr, WhisperASR) and self.settings.asr_names:
            return await asyncio.to_thread(asr.transcribe, audio, language, None, self.hints())
        return await asyncio.to_thread(asr.transcribe, audio, language)

    def hints(self) -> Hints | None:
        """What the Tamil recogniser is told to expect: the documents' names (duplex.hearing)."""
        if self.glossary is None:
            return None
        # (Not the names of a machine-made English copy, some 600 for a novel: the margins in
        # hearing.py were set with the 192 names of a hand-checked list, and a list mined
        # from the book was tried for the recogniser and gained nothing.)
        with self.glossary._lock:
            names = tuple(sorted({ta for d in self.glossary.docs.values() if not d.get("copy_of")
                                  for ta in d["names"].values() if ta}))
        if getattr(self, "_hints_key", None) != names:
            self._hints_key, self._hints = names, Hints(names)
        return self._hints

    # ------------------------------------------------------------------ name glossary
    def known_names(self, lang: str) -> set[str]:
        """The names in the documents, as a question in `lang` would contain them."""
        if self.glossary is None:
            return set()
        with self.glossary._lock:
            names = [(en, ta) for d in self.glossary.docs.values() for en, ta in d["names"].items()]
        key = (lang, len(names), hash(tuple(names)))
        if getattr(self, "_stems_key", None) != key:
            self._stems_key, self._stems = key, name_stems([ta if lang == "ta" else en for en, ta in names], lang)
        return self._stems

    def all_names(self) -> dict[str, str]:
        """Every document's names, {as the document spells it: in Tamil}."""
        if self.glossary is None:
            return {}
        with self.glossary._lock:
            return {en: ta for d in self.glossary.docs.values() for en, ta in d["names"].items() if ta}

    def shown_passages(self, hits: list, lang: str) -> list[str] | None:
        """Passage texts as the LLM should see them. In a Tamil conversation, names in
        English passages get their Tamil spelling in brackets, from the document's
        glossary, so the answer spells them the same way every time."""
        if lang != "ta" or self.glossary is None:
            return None
        return [annotate(h.chunk.text, self.glossary.names(h.chunk.doc)) if h.chunk.lang == "en" else h.chunk.text
                for h in hits]

    def respell_answer(self, text: str, info: dict, hits: list, question: str, lang: str) -> str:
        """An answer with its names spelt as the documents' name lists spell them. In Tamil
        (glossary.respell_tamil) the names looked for are those in the English passages the
        answer was written from, in the question and in the second reading. In English
        (glossary.respell_english) they are the names of the documents the passages come
        from, and a word that stands in those passages is never changed: this is for the
        second reader's own spellings ("Poonkuzhali" for the book's Poonkuzlali), which reach
        the answer when it is written around that reading."""
        if self.glossary is None or not self.settings.respell_names or not hits:
            return text
        if lang == "en":
            known = info.get("answer_names_en")
            if known is None:
                names: dict[str, str] = {}
                for doc in dict.fromkeys(h.chunk.doc for h in hits):
                    names.update(self.glossary.names(doc))
                shown = frozenset(w.lower() for h in hits for w in re.findall(r"[A-Za-z][A-Za-z-]*", h.chunk.text))
                known = info["answer_names_en"] = (names, shown)
            return respell_english(text, known[0], leave=known[1]) if known[0] else text
        if lang != "ta":
            return text
        names = info.get("answer_names")
        if names is None:
            every = self.all_names()
            found = [n for t in (self.shown_passages(hits, lang) or []) for n in _ANNOTATED.findall(t)]
            found += [every[en] for en in names_asked(question, every)]
            names = info["answer_names"] = list(dict.fromkeys(found))
        read = info.get("reading") or ""
        if read:
            names = names + [n for n in _ANNOTATED.findall(annotate(read, self.all_names())) if n not in names]
        return respell_tamil(text, names) if names else text

    async def _agaram(self, content: str, max_tokens: int = 80) -> str:
        b = llm_backends()[self.settings.translate_llm]
        r = await self._http.post(f"{b.url}/chat/completions", timeout=30, json={
            "model": b.model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0, **b.extra})
        r.raise_for_status()
        return (r.json()["choices"][0]["message"]["content"] or "").strip()

    async def work_title(self, doc: str) -> str:
        """'Title by Author' for a document, from its opening lines; the translator
        spells names far better when it recognises the work they come from."""
        opening = " ".join(c.indexed for c in self.kb.chunks if c.doc == doc)[:900]
        b = llm_backends()[self.settings.llm]
        try:
            r = await self._http.post(f"{b.url}/chat/completions", timeout=30, json={
                "model": b.model, "max_tokens": 30, "temperature": 0, **b.extra, "messages": [
                    {"role": "system", "content": "Give the original title and the author of the work this text comes "
                     "from, as 'Title by Author', in at most six words. If the text gives the title in its original "
                     "language, use that. Do not mention translators. Output only that."},
                    {"role": "user", "content": opening}]})
            r.raise_for_status()
            title = (r.json()["choices"][0]["message"]["content"] or "").strip().splitlines()[0].strip(" .\"'")
            return title[:100] or Path(doc).stem
        except Exception:
            return Path(doc).stem

    async def build_glossary(self, doc: str, title: str | None = None) -> int:
        """First-draft Tamil spellings for the names in an English document. Entries
        already present (edited by hand) are kept. Returns the number of names filled."""
        text = "\n".join(c.text for c in self.kb.chunks if c.doc == doc and c.lang == "en")
        names = [n for n, _ in extract_names(text)]
        if not names:
            if text:
                self.glossary.put(doc, status="ready", names={}, merge=True)
            else:
                self.glossary.remove(doc)
            return 0
        title = title or self.glossary.entry(doc)["title"] or await self.work_title(doc)
        self.glossary.put(doc, title=title, status="building")
        carrier = "Translate to Tamil: In the book {title}, {name} is an important name."
        filled = 0
        try:
            baselines = [await self._agaram(carrier.format(title=title, name=n)) for n in ("Xyzzy", "Rama")]
            keep = self.glossary.names(doc)
            found: dict[str, str] = {}
            for name in names:
                if keep.get(name):
                    continue
                # "zl" for the Tamil letter ழ is one translator's habit; "zh" is the usual way.
                asked = name.replace("zl", "zh").replace("Zl", "Zh")
                tamil = name_from_translations(await self._agaram(carrier.format(title=title, name=asked)), baselines)
                if plausible(name, tamil):
                    found[name] = tamil
                    filled += 1
                if len(found) % 25 == 0 and found:
                    self.glossary.put(doc, names=found, merge=True)
            self.glossary.put(doc, names=found, merge=True)
        except Exception as exc:
            log.warning("glossary for %s stopped early: %s", doc, exc)
        finally:
            if any(c.doc == doc for c in self.kb.chunks):
                self.glossary.put(doc, status="ready")
            else:                                   # the document was removed while this ran
                self.glossary.remove(doc)
        return filled

    # ------------------------------------------------------------------ second opinion
    def no_match(self, hits: list, question: str = "") -> bool:
        """Nothing in the documents matches the question (see Settings.no_match), or it is plainly
        small talk. A document's own description as the best passage is a match: "what files do
        you have?"."""
        if not hits:
            return False
        return small_talk(question) or (hits[0].score < self.settings.no_match and not hits[0].chunk.id.startswith("about:"))

    def _check_inputs(self, question: str, info: dict, hits: list, lang: str, store: bool = True) -> tuple[str, str]:
        """(the passages as the answering model saw them, the question with its spelled-out forms)."""
        shown = self.shown_passages(hits, lang) or [h.chunk.text for h in hits]
        block = "\n".join(f"[{i}] {h.chunk.heading + ': ' if h.chunk.heading else ''}{t}"
                          for i, (h, t) in enumerate(zip(hits, shown), 1))
        question = info.get("respelled") or question
        notes = [x for x in (info.get("standalone"), info.get("translated")) if x and x != question]
        asked = question + (f" ({' / '.join(dict.fromkeys(notes))})" if notes else "")
        if store:
            info["check_inputs"] = (block, asked)
        return block, asked

    def checkable(self, hits: list) -> bool:
        return self.checker is not None and bool(hits) and hits[0].score >= self.settings.check_min_match

    def start_reading(self, question: str, info: dict, hits: list, lang: str) -> asyncio.Task | None:
        """Starts the second reader (duplex/check.py) on the question; it runs while the answer
        is being written. None when answers are not checked here."""
        if not self.settings.second_reader or not self.checkable(hits):
            return None
        if info.get("follow") or info.get("standalone"):
            # A follow-up ("on which days?") is answered with the earlier question in view; the
            # second reader would see it without, and read another passage's days.
            return None
        if hits[0].chunk.lang != "en":
            # The second reader is the checking model, which reads Tamil less well than the
            # answering one: over Tamil passages its own slips cost as many right answers as
            # its catches saved (question bank: 368 right and 13 wrong with it, 370 and 14 without).
            return None
        block, asked = self._check_inputs(question, info, hits, lang)
        return asyncio.ensure_future(self.checker.read(block, asked))

    async def _own(self, block: str, asked: str, answer: str) -> float | None:
        """How sure the answering model itself is that `answer` is written in the passages (0..1)."""
        b = llm_backends()[self.settings.llm]
        try:
            r = await self._http.post(f"{b.url}/chat/completions", timeout=20, json={
                "model": b.model, "messages": own_messages(block, asked, answer), "max_tokens": 1,
                "temperature": 0, "logprobs": True, "top_logprobs": 10, **b.extra})
            r.raise_for_status()
            return yes_share(r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"])
        except Exception as exc:
            log.warning("own-confidence check unavailable: %s", exc)
            return None

    async def answer_supported(self, question: str, info: dict, hits: list, lang: str, answer: str,
                               said: str = "") -> bool | None:
        """Is what `answer` says written in the passages it was given? None = not checked
        (no checker, nothing matched, or the checker gave no verdict). `said`: the sentences of
        the same answer already accepted, when `answer` is a later one; for those the checker's
        word alone decides, since a wrong "no" there costs a detail and not the answer."""
        if not self.checkable(hits):
            return None
        block, asked = self._check_inputs(question, info, hits, lang)
        if said and lang == "ta" and hits[0].chunk.lang == "en" and self.settings.check_later_in_english:
            # A later Tamil sentence over English passages is put into English first: the
            # checker reads Tamil too poorly to see a wrong relation or a mangled name in it.
            en_said, en = await self.in_english(said, answer)
            if en:
                return await self.checker.supported(block, asked, en, en_said or said)
        if said and self.settings.check_later_twice and len(hits) > 1:
            # Asked twice, the passages in either order: the checker's word on one sentence
            # changes from one asking to the next, and a "no" either way ends the answer.
            # (Not for a translated sentence: there the second asking caught nothing more and
            # turned down more right sentences.)
            flipped, _ = self._check_inputs(question, info, hits[::-1], lang, store=False)
            both = await asyncio.gather(self.checker.supported(block, asked, answer, said),
                                        self.checker.supported(flipped, asked, answer, said))
            return False if False in both else True if True in both else None
        verdict = await self.checker.supported(block, asked, answer, said)
        if said:
            return verdict
        if verdict is False:
            if info.get("strict") or (self.settings.check_no_stands_ta and lang == "ta" and hits[0].chunk.lang == "ta"):
                # A Tamil answer over Tamil passages, or an answer from the next passages
                # after a decline (`rag_more`): the checker's "no" stands on its own.
                return False
            # The checker reads Tamil less well than the answering model: its "no" stands
            # only if the answering model is not sure of the answer either.
            sure = await self._own(block, asked, answer)
            if sure is None or sure >= self.settings.check_own_floor:
                return True
        return verdict

    async def in_english(self, said: str, sentence: str) -> tuple[str, str]:
        """(the Tamil sentences already spoken, the next Tamil sentence) in English, for the
        check of a later sentence; ("", "") if the translator is unavailable. They are
        translated together, so that the translator knows who the next sentence's அவர் is
        (alone it was "He" for a woman, and the checker then said no to right sentences), and
        names are written as the documents spell them."""
        b = llm_backends().get(self.settings.translate_llm)
        if b is None:
            return "", ""
        text = f"{said} {sentence}".strip()
        try:
            r = await self._http.post(f"{b.url}/chat/completions", timeout=5, json={
                "model": b.model, "messages": [{"role": "user", "content":
                    "Translate this Tamil text into English. Output only the English text.\n\n" + text}],
                "max_tokens": 160, "temperature": 0, **b.extra})
            r.raise_for_status()
            english = " ".join((r.json()["choices"][0]["message"]["content"] or "").split())
        except Exception as exc:
            log.warning("translation for the check unavailable: %s", exc)
            return "", ""
        names = self.all_names() if self.settings.name_spelling else {}
        if names:
            english = document_spelling(english, names_asked(text, names))
        chunker = SentenceChunker(soft_split_chars=10 ** 6)        # whole sentences: no split at a comma
        parts = list(chunker.push(english))
        tail = chunker.flush()
        parts += [tail] if tail else []
        return (" ".join(parts[:-1]), parts[-1]) if parts else ("", "")

    async def first_verdict(self, question: str, info: dict, hits: list, lang: str, answer: str,
                            reading: asyncio.Task | None) -> tuple[bool | None, str]:
        """The verdict on the first sentence of an answer, and, when it is rejected because the
        second reader's own answer is the better supported one, that answer (else "").

          * the second reader found nothing: rejected;
          * the two agree, or there is no second reading: the yes/no check decides, as before;
          * they differ: the answering model says how sure it is of each. The second reading
            wins if the answering model is sure of it (`check_own_floor`) and at least as sure
            as of its own answer: the answer is rejected and written again around it. Otherwise
            the first answer stands if the answering model is sure of it, and is rejected if it
            is not.
        A bare yes or no from the second reader is not compared (see `check.bare_yes_no`)."""
        if not self.checkable(hits):
            return None, ""
        read = ""
        if reading is not None:
            try:
                read = await asyncio.wait_for(asyncio.shield(reading), self.settings.second_reader_wait_s)
            except Exception:                               # slow or failed: go on without it
                read = ""
        if not read or bare_yes_no(read) or says_nothing(info.get("check_inputs", ("", question))[1], read):
            return await self.answer_supported(question, info, hits, lang, answer), ""
        info["reading"] = read
        if not_stated(read):
            info["readers"] = "not stated"
            return False, ""
        block, asked = self._check_inputs(question, info, hits, lang)
        same, verdict = await asyncio.gather(self.checker.agree(asked, answer, read),
                                             self.answer_supported(question, info, hits, lang, answer))
        if same is not False:
            info["readers"] = "agree"
            return verdict, ""
        if self.settings.reader_settle:
            # Who is right takes further readings, which need the answering model free: the
            # caller stops the answer being written and then calls `settle`.
            info["readers"], info["differ"] = "differ", (answer, read)
            return False, ""
        mine, theirs = await self._own(block, asked, answer), await self._own(block, asked, read)
        if mine is None or theirs is None:
            info["readers"] = "differ"
            return verdict, ""
        info["own"] = (round(mine, 2), round(theirs, 2))
        floor = self.settings.check_own_floor
        if theirs >= mine and theirs >= floor:
            info["readers"] = "differ: second reading taken"
            return False, read
        info["readers"] = "differ: first answer kept" if mine >= floor else "differ: neither sure"
        return mine >= floor, ""

    async def _short_reading(self, passages: str, asked: str) -> str:
        """The answering model's own answer in the second reader's short form ("" if none)."""
        b = llm_backends()[self.settings.llm]
        try:
            r = await self._http.post(f"{b.url}/chat/completions", timeout=20, json={
                "model": b.model, "messages": read_messages(passages, asked), "max_tokens": 24, "temperature": 0, **b.extra})
            r.raise_for_status()
            text = (r.json()["choices"][0]["message"]["content"] or "").strip()
            return text.splitlines()[0].strip() if text else ""
        except Exception as exc:
            log.warning("short reading unavailable: %s", exc)
            return ""

    async def after_decline(self, question: str, info: dict, hits: list, lang: str,
                            reading: asyncio.Task | None) -> str:
        """The answering model opened with "not in my documents". Returns the second reader's
        answer if it gave one and further readings bear it out, for the answer to be written
        around it; "" if the decline stands.

        Written out in full under its rules, the answering model declines relations stated the
        other way round: "Kalyani -- ... Sundara Chozla's mother" for "Who is Kalyani's son?",
        "Murugaiyyan -- Poonkuzlali's brother" for "Who is Murugaiyyan's sister?". Asked for a
        bare name (the second reader's form, which has such an example) it finds them. So when
        the second reader has an answer, three more readings are taken: the second reader with
        the passages in the other order, and the answering model in the short form in both
        orders. The answer is taken if the second reader gives it again AND the answering model
        gives it at least once: both models, each reading alone, and the second reader twice.
        (Any two of the three was tried first: it also took "Nandini is over seventy", which
        the second reader had not repeated.) Measured in duplex/check.py."""
        if not self.settings.decline_recheck or reading is None or not self.checkable(hits):
            return ""
        try:
            read = await asyncio.wait_for(asyncio.shield(reading), self.settings.second_reader_wait_s)
        except Exception:
            return ""
        block, asked = self._check_inputs(question, info, hits, lang)
        if not read or not_stated(read) or bare_yes_no(read) or says_nothing(asked, read):
            return ""
        info["reading"] = read
        flipped, _ = self._check_inputs(question, info, hits[::-1], lang, store=False)

        async def same(x: str) -> bool:
            return bool(x) and not not_stated(x) and bool(await self.checker.agree(asked, x, read))

        again_task = asyncio.ensure_future(self.checker.read(flipped, asked))
        s1 = await self._short_reading(block, asked)         # one after the other: the answering model has one slot
        s2 = await self._short_reading(flipped, asked)
        again = await again_task
        votes = await asyncio.gather(same(again), same(s1), same(s2))
        taken = bool(votes[0] and (votes[1] or votes[2]))
        info["recheck"] = {"again": again, "short": [s1, s2], "votes": [bool(v) for v in votes]}
        info["readers"] = "declined: second reading taken" if taken else "declined: second reading not borne out"
        return read if taken else ""

    async def settle(self, question: str, info: dict, hits: list, lang: str) -> tuple[str, str]:
        """The two readers gave different answers (`info["differ"]`). Returns what to do:
        ("take", the second reading), ("keep", "") for the first answer, or ("decline", "").

        Neither model's confidence tells who is right (duplex/check.py). What does: a reader
        that has misread seldom misreads the same way twice. So the passages are read again in
        the opposite order, by the second reader and, in the second reader's short form, by the
        answering model (in both orders). On 31 hand-labelled disagreements the second reader
        repeated itself in 12 of the 17 it had right and in 2 of the 14 it had wrong; the
        answering model's short readings sided with its own first answer both times in 11 of
        the 14 where that answer was right, and in none of the 17 where it was wrong.

          the second reader repeats itself:  its reading is taken, unless both short readings
                                             by the answering model side with the first answer
          it does not:                       the first answer is kept if a short reading sides
                                             with it; the reading is taken if one sides with
                                             that and none with the first answer; else decline
        A kept first answer must also pass the answering model's own confidence (`check_own_floor`),
        unless the second reader's second reading sided with it."""
        answer, read = info["differ"]
        block, asked = self._check_inputs(question, info, hits, lang)
        flipped, _ = self._check_inputs(question, info, hits[::-1], lang, store=False)
        short = lambda passages: self._short_reading(passages, asked)   # noqa: E731

        async def side(x: str) -> str:
            """Which answer a short reading sides with: "R" the second reading, "B" the first answer."""
            if not x or not_stated(x):
                return ""
            with_reading, with_answer = await asyncio.gather(self.checker.agree(asked, x, read),
                                                             self.checker.agree(asked, answer, x))
            return "R" if with_reading and not with_answer else "B" if with_answer and not with_reading else ""

        again_task = asyncio.ensure_future(self.checker.read(flipped, asked))
        s1 = await short(block)                              # one after the other: the answering model has one slot
        s2 = await short(flipped)
        again = await again_task
        usable = bool(again) and not not_stated(again)
        repeats, with_answer, v1, v2 = await asyncio.gather(
            self.checker.agree(asked, again, read) if usable else asyncio.sleep(0, False),
            self.checker.agree(asked, answer, again) if usable else asyncio.sleep(0, False),
            side(s1), side(s2))
        votes = [v1, v2]
        if repeats:
            decision = "keep" if votes == ["B", "B"] else "take"
        else:
            decision = "keep" if "B" in votes else "take" if "R" in votes else "decline"
        if decision == "keep":
            # Reading the same way twice is not being right: "Who is Arulmozli's elder brother?"
            # got "Sundara Chozla" every time. The first answer stands only if the answering
            # model also finds it in the passages when asked outright.
            # (Not needed when the second reader's own second reading came out as the first
            # answer: then three readings by two models stand against its first one.)
            if not (with_answer and not repeats):
                sure = await self._own(block, asked, answer)
                if sure is not None and sure < self.settings.check_own_floor:
                    decision = "decline"
        info["settle"] = {"again": again, "repeats": bool(repeats), "with_answer": bool(with_answer),
                          "short": [s1, s2], "sides": votes}
        info["readers"] = {"take": "differ: second reading taken", "keep": "differ: first answer kept",
                           "decline": "differ: neither sure"}[decision]
        return decision, read if decision == "take" else ""

    async def matches_reading(self, question: str, info: dict, hits: list, lang: str, answer: str, read: str) -> bool:
        """An answer written around the second reading says what that reading says.

        After a decline (`after_decline`) the sentence must pass the yes/no check as well, and
        there the checker's "no" stands: no full answer of the answering model's own is behind
        this one. That turns down "Kodi Karai is Murugaiyyan's father" and "Malayaman is
        Kundavai's father", which both models give as a bare name and the checker refuses as a
        sentence; of ten right answers taken after a decline it turned down one."""
        block, asked = self._check_inputs(question, info, hits, lang)
        if str(info.get("readers", "")).startswith("declined"):
            same, written = await asyncio.gather(self.checker.agree(asked, answer, read),
                                                 self.checker.supported(block, asked, answer))
            if written is False:
                info["readers"] = "declined: second reading not supported"
            return same is not False and written is not False
        return await self.checker.agree(asked, answer, read) is not False

    def name_alone(self, sentence: str, read: str, question: str, info: dict, lang: str) -> str:
        """The first sentence of a Tamil answer written around the second reading `read`: if
        that reading is nothing but names and the sentence has words that are neither the
        question's nor a name's, the names alone (see glossary.name_alone)."""
        if lang != "ta" or self.glossary is None or not self.settings.respell_names:
            return sentence
        every = self.all_names()
        said = only_names(respell_english(read, every), every)
        return name_alone(sentence, question, said, info.get("answer_names") or []) if said else sentence

    def hint_for(self, read: str, hits: list, lang: str) -> str:
        """The second reading as it is shown to the answering model: with names spelt as the
        documents spell them (the second reader writes "Poonkuzhalai" now and then, and the
        answering model, asked whether the passages bear that out, says no), and in a Tamil
        conversation with the Tamil spelling beside each name, like the passages."""
        if self.glossary is None or not hits:
            return read
        if self.settings.respell_names:
            names: dict[str, str] = {}
            for doc in dict.fromkeys(h.chunk.doc for h in hits):
                names.update(self.glossary.names(doc))
            read = respell_english(read, names) if names else read
        return annotate(read, self.all_names()) if lang == "ta" else read

    # ------------------------------------------------------------------ document overviews
    async def build_overview(self, doc: str) -> str:
        """Writes the short description of a document ("" if it could not be written)."""
        chunks = [c for c in self.kb.chunks if c.doc == doc]
        if not chunks or self.about is None:
            return ""
        if self.glossary is not None and self.glossary.entry(doc).get("copy_of"):
            return ""               # a machine-made English copy (twin.py): the Tamil document's description stands for both
        lang = "ta" if sum(c.lang == "ta" for c in chunks) * 2 >= len(chunks) else "en"
        title = self.glossary.entry(doc)["title"] if self.glossary is not None else ""
        file, _, part = doc.partition(PART_SEP)
        if part:
            # One part of a book stored as several documents (duplex/book.py). Only the first
            # holds the title page. Asked to describe a later part from sample passages, the
            # model made a story up around the part's name ("the life of the Buddha" for a part
            # that opens in a Buddhist monastery), so a later part is described from its
            # bookmarks alone: what it is a part of and which chapters it holds.
            first = next((c for c in self.kb.chunks if c.doc.startswith(file + PART_SEP) and c.heading), None)
            work = first.heading.split(PART_SEP)[0] if first else ""
            if first is not None and first.doc != doc and work and work != part:
                text = part_description(work, part, chunks, lang)
                self.about.put(doc, lang, text)
                return text
            title = title or (f"{work}: {part}" if work and work != part else part)
        b = llm_backends()[self.settings.llm]
        try:
            r = await self._http.post(f"{b.url}/chat/completions", timeout=120, json={
                "model": b.model, "max_tokens": 220, "temperature": 0, **b.extra,
                **({"grammar": SCRIPT_GRAMMAR[lang]} if b.grammar else {}), "messages": [
                    {"role": "system", "content": ABOUT_SYSTEM[lang]},
                    {"role": "user", "content": (f"Title: {title}\n\n" if title else "") + sample(chunks)}]})
            r.raise_for_status()
            text = " ".join((r.json()["choices"][0]["message"]["content"] or "").split())
        except Exception as exc:
            log.warning("overview for %s not written: %s", doc, exc)
            return ""
        if text and any(c.doc == doc for c in self.kb.chunks):      # not removed meanwhile
            self.about.put(doc, lang, text)
        return text

    async def ensure_overviews(self) -> None:
        """Writes the description of every document that has none, drops those of documents that are gone."""
        if self.kb is None or self.about is None:
            return
        present = list(dict.fromkeys(c.doc for c in self.kb.chunks))
        for doc in [d for d in self.about.docs if d not in present]:
            self.about.remove(doc)
        for doc in present:
            if doc not in self.about.docs:
                await self.build_overview(doc)

    def _overview_hits(self) -> list:
        """Each document's description as a passage of that document (at most eight)."""
        if self.about is None:
            return []
        ids = {c.doc: c.doc_id for c in self.kb.chunks}
        return [Hit(Chunk(f"about:{ids[doc]}", ids[doc], doc, e["lang"], ABOUT_HEADING[e["lang"]], e["text"]), 0.0, 0.0)
                for doc, e in list(self.about.docs.items())[:8] if doc in ids]

    async def translate(self, question: str, to: str) -> str:
        """The question in the other language ("" if the translator is unavailable).
        A Tamil question cannot name "Vandiya Devan" the way an English book spells it;
        its English translation can."""
        b = llm_backends().get(self.settings.translate_llm)
        if b is None:
            return ""
        ask = ("Translate this Tamil question into English. Output only the English question."
               if to == "en" else "Translate this English question into Tamil. Output only the Tamil question.")
        try:
            r = await self._http.post(f"{b.url}/chat/completions", json={
                "model": b.model, "messages": [{"role": "user", "content": f"{ask}\n\n{question}"}],
                "max_tokens": 60, "temperature": 0, **b.extra})
            r.raise_for_status()
            text = (r.json()["choices"][0]["message"]["content"] or "").strip()
            return text.splitlines()[0].strip() if text else ""
        except Exception as exc:
            log.warning("question translation unavailable: %s", exc)
            return ""

    async def english_of(self, texts: list[str], known: dict[str, str]) -> None:
        """Fills `known` with the English meaning of each Tamil text it lacks."""
        missing = [t for t in dict.fromkeys(texts) if t and t not in known]

        async def one(text: str) -> str:
            try:
                out = await self._agaram("Translate this Tamil sentence into English. Output only the English "
                                         f"sentence.\n\n{text[:300]}")
                return out.splitlines()[0].strip() if out else ""
            except Exception as exc:
                log.warning("gloss unavailable: %s", exc)
                return ""

        # One translation per text even when two callers ask at once (the session prepares
        # the last exchange in the background; a quick follow-up asks for it again).
        tasks = {}
        for text in missing:
            task = self._glossing.get(text)
            if task is None:
                task = self._glossing[text] = asyncio.ensure_future(one(text))
                task.add_done_callback(lambda _t, key=text: self._glossing.pop(key, None))
            tasks[text] = task
        for text, task in tasks.items():
            out = await task
            if out:
                known[text] = out

    async def _rewrite(self, q1: str, a1: str, question: str, lang: str) -> str:
        b = llm_backends()[self.settings.llm]
        r = await self._http.post(f"{b.url}/chat/completions", json={
            "model": b.model, "messages": rewrite_messages(q1, a1, question, lang),
            "max_tokens": 60, "temperature": 0, **b.extra, **({"grammar": ENGLISH_ONLY} if b.grammar else {})})
        r.raise_for_status()
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        return text.splitlines()[0].strip() if text else ""

    async def standalone_question(self, history: list[dict], question: str, lang: str,
                                  thread: Thread | None = None) -> str:
        """`question` rewritten in English so that it stands on its own ("" on failure).
        `thread` supplies what is already known about the earlier turn: the spelled-out
        form of a previous follow-up, and English meanings of Tamil lines."""
        thread = thread or Thread()
        q1, a1 = last_exchange(history)
        full = thread.spelled.get(q1)                       # the previous question was itself a follow-up
        try:
            if lang == "en":
                return await self._rewrite(f"{q1} ({full})" if full else q1, a1[:300], question, "en")
            await self.english_of([q1, a1], thread.english)
            q1_en, a1_en = full or thread.english.get(q1, ""), thread.english.get(a1, "")
            both = lambda ta, en: f"{ta} ({en})" if en else ta          # noqa: E731
            english = await self._rewrite(both(q1, q1_en), both(a1[:300], a1_en), question, "ta")
            if english and q1_en and unresolved(english):
                # A pronoun survived the translation: resolve it in English.
                english = await self._rewrite(q1_en, a1_en, english, "en") or english
            return english
        except Exception as exc:
            log.warning("follow-up rewrite unavailable: %s", exc)
            return ""

    async def retrieve(self, question: str, earlier: list[dict], lang: str, thread: Thread,
                       info: dict | None = None) -> list:
        """`search` for the next question of a conversation. `earlier` is the history
        before this question; `thread` is what the conversation carries along, and is
        updated here (the caller sets `thread.last_doc` once it knows the answer)."""
        info = {} if info is None else info
        asked = next((m["content"] for m in reversed(earlier) if m["role"] == "user"), "")
        previous = thread.spelled.get(asked) or asked
        hits = await self.search(question, previous, thread.last_doc if previous else "", lang, info,
                                 history=earlier, carry=thread.last_hits, thread=thread)
        if hits:
            thread.last_hits = list(dict.fromkeys(h.chunk.id.split("#")[0] for h in hits))   # "#": one entry of a list passage
            if info.get("spelled"):
                thread.spelled[question] = info["spelled"]
            if lang == "ta" and info.get("english"):
                thread.english[question] = info["english"]
        return hits

    async def search(self, question: str, previous: str = "", prefer_doc: str = "", lang: str = "ta",
                     timing: dict | None = None, history: list[dict] | None = None,
                     carry: list[str] | None = None, thread: Thread | None = None) -> list:
        """Top passages for a question; [] while the knowledge base is empty.

          1. forms of the question: as asked; translated when the files include the
             other language; and, for a follow-up, rewritten to stand on its own;
             names in a question are written as the documents spell them first
             (glossary.document_spelling: "Ravitasan" -> "Ravidasa");
          2. candidates: vector search with each form, the passages that share most of
             each form's wording (`KnowledgeBase.worded`), plus (follow-up) the previous
             question read together with this one, and the previous turn's passages
             and their neighbours (`carry`);
          3. rerank: a cross-encoder scores every candidate against the question in the
             passage's own language; the best `rag_top_k` go to the LLM."""
        if self.kb is None or not self.kb.chunks:
            return []
        s = self.settings
        other = "en" if lang == "ta" else "ta"
        t0 = time.perf_counter()
        follow = bool(history) and leans_on_conversation(question, lang, self.known_names(lang))
        if timing is not None:
            timing["follow"] = follow
        form: dict[str, str] = {lang: question}            # the question, per language
        if follow:
            english = await self.standalone_question(history, question, lang, thread)
            if english and lang == "en":
                form["en"] = english
            elif english:
                form["en"] = english
                if self.kb.has_language("ta"):              # needed to score Tamil passages
                    tamil = await self.translate(english, "ta")
                    if tamil:
                        form["ta"] = tamil
        if other not in form and self.kb.has_language(other):
            translated = await self.translate(form[lang], other)
            if translated:
                form[other] = translated
        names = self.all_names() if s.name_spelling else {}
        if names and form.get("en"):
            # Names as the documents spell them (duplex/glossary.py): in the translation of a
            # Tamil question, and in an English question typed or heard with another spelling.
            if lang == "ta":
                said = " ".join([question] + ([m["content"] for m in history[-2:]] if follow and history else []))
                form["en"] = document_spelling(form["en"], names_asked(said, names))
            else:
                form["en"] = respell_english(form["en"], names)
                if timing is not None and not follow and form["en"] != question:
                    timing["respelled"] = form["en"]
        if timing is not None:
            if len(form) > 1 or follow:
                timing["translate_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            if form.get(other):
                timing["translated"] = form[other]
            if form.get("en"):
                timing["english"] = form["en"]
            if follow and form.get("en") and form["en"] != question:
                # The follow-up spelled out in full, in English: shown to the answering model
                # beside the question, and kept for the next follow-up. (In a Tamil
                # conversation its Tamil translation is used for scoring Tamil passages
                # only: shown to the model, a slip in it such as "where" for "in what"
                # replaced the question that was actually asked.)
                timing["standalone"] = timing["spelled"] = form["en"]
        bundle = f"{previous} {question}" if previous else ""

        def run() -> list:
            found: dict[str, object] = {}
            asked = {question, *form.values(), *([bundle] if bundle else [])}
            for q in asked:
                for h in self.kb.search(q, s.rag_candidates, prefer_doc=prefer_doc):
                    found.setdefault(h.chunk.id, h)
            for q in asked:
                for h in self.kb.worded(q, s.rag_worded):
                    found.setdefault(h.chunk.id, h)
            for h in self._overview_hits():                 # "what is this book?" matches no passage of it
                found.setdefault(h.chunk.id, h)
            carried: set[str] = set()
            if follow and carry:
                # The previous turn's passages and the ones either side of them.
                pos = {c.id: i for i, c in enumerate(self.kb.chunks)}
                for cid in carry:
                    i = pos.get(cid)
                    if i is None:
                        continue
                    for j in (i - 1, i, i + 1):
                        if 0 <= j < len(self.kb.chunks) and self.kb.chunks[j].doc == self.kb.chunks[i].doc:
                            c = self.kb.chunks[j]
                            carried.add(c.id)
                            found.setdefault(c.id, Hit(c, 0.0, 0.0))
            hits = list(found.values())
            if s.split_entries:
                # A passage that is a list of entries is judged, and shown, entry by entry.
                spread = []
                for h in hits:
                    parts = [] if h.chunk.id.startswith("about:") else \
                        entries_of(h.chunk.text, self.glossary.names(h.chunk.doc) if self.glossary is not None else None)
                    if len(parts) > 1:
                        c = h.chunk
                        spread += [Hit(Chunk(f"{c.id}#{i}", c.doc_id, c.doc, c.lang, c.heading, part), h.cosine, h.score)
                                   for i, part in enumerate(parts)]
                    else:
                        spread.append(h)
                hits = spread
                have = {h.chunk.id for h in hits}
                hits += [h for h in self._named_entries(form, question) if h.chunk.id not in have]
            if self.reranker is None:
                return sorted(hits, key=lambda h: -h.score)[: s.rag_top_k]
            in_lang = lambda h: form.get(h.chunk.lang) or question     # noqa: E731
            t1 = time.perf_counter()
            score = self.reranker.scores([(in_lang(h), h.chunk.indexed) for h in hits])
            if follow:
                # Also as asked, and read together with the previous question: whichever
                # reading fits a passage best counts.
                for text in ([bundle] if bundle else []) + [question]:
                    score = np.maximum(score, self.reranker.scores([(text, h.chunk.indexed) for h in hits]))
                score = score + 0.05 * np.array([h.chunk.id.split("#")[0] in carried for h in hits])
            for h, sc in zip(hits, score):
                h.score = float(sc)
            if timing is not None:
                timing["candidates"], timing["rerank_ms"] = len(hits), round((time.perf_counter() - t1) * 1000.0, 1)
            if asks_about_document(question, *form.values()):
                # About the document itself, and nothing in it matches well: the answer comes
                # from the descriptions alone (the document last answered from first). The
                # weak passages are left out: beside "who wrote this book?" a copyright page
                # naming the translator as "the author of this translation" won.
                about = [h for h in hits if h.chunk.id.startswith("about:")]
                top = max((h.score for h in hits if h not in about), default=0.0)
                if about and top < WEAK_MATCH:
                    about.sort(key=lambda h: (h.chunk.doc != prefer_doc, -h.score))
                    for rank, h in enumerate(about):
                        h.score = max(h.score, top) + 0.02 - 0.01 * rank
                    return about[: s.rag_top_k]
            # The same passage uploaded twice (say as Word and as PDF) must not fill the
            # few slots the LLM gets; keep the best copy only.
            best, seen = [], set()
            for h in sorted(hits, key=lambda h: -h.score):
                key = "".join(h.chunk.text.split())[:160]
                if key not in seen:
                    seen.add(key)
                    best.append(h)
            # (Tried: dropping passages that score far below the best one. It lost passages
            # that held the answer, e.g. the section after the one a follow-up refers to,
            # and follow-ups fell from 42/45 to 37/45. All top-k passages are kept.)
            if best and s.other_file_ratio > 0:
                # A passage from ANOTHER file that scores far below the best one is left out.
                # (Dropping every weak passage lost the next section of the same document, see
                # above; this keeps those.) With a 7,700-passage Tamil novel in the index, an
                # unrelated scene took the third place beside a manual's two passages (0.27
                # beside 0.98), and the answering model, shown it, declined what it had answered
                # before: follow-ups fell from 90 to 80 of 96.
                file = lambda h: h.chunk.doc.split(PART_SEP)[0]       # noqa: E731
                home, floor = file(best[0]), s.other_file_ratio * best[0].score
                if follow and prefer_doc and best[0].score < WEAK_MATCH:
                    # A follow-up that nothing matches well stays with the file the conversation
                    # is about: "when is it served?" after the canteen's tea found a scene of the
                    # novel at 0.11, which pushed the canteen passage out of the three shown.
                    home, floor = prefer_doc.split(PART_SEP)[0], WEAK_MATCH
                best = [h for h in best if file(h) == home or h.score >= floor
                        or h.chunk.id.startswith("about:")]
            if timing is not None and s.rag_more > 0:
                # What the reranker rated next, for one more look after a decline (`rag_more`).
                timing["more"] = [h for h in best[s.rag_top_k: s.rag_top_k + s.rag_more]
                                  if h.score >= WEAK_MATCH and not h.chunk.id.startswith("about:")]
            return self._with_neighbours(best[: s.rag_top_k])
        return await asyncio.to_thread(run)

    def _with_neighbours(self, hits: list) -> list:
        """A chosen passage of a book, with the passages before and after it in the same
        chapter (`book_neighbours` each side): a fact told across a paragraph break, or the
        sentence that says who "he" is, sits next door more often than anywhere else.
        A passage already shown beside an earlier hit is not shown twice."""
        n = self.settings.book_neighbours
        if n <= 0 or not any(h.chunk.seq for h in hits):
            return hits
        at = {(c.doc_id, c.seq): c for c in self.kb.chunks if c.seq}
        out, shown = [], set()
        for h in hits:
            c = h.chunk
            if not c.seq or "#" in c.id or c.id.startswith("about:"):
                out.append(h)
                continue
            parts = [at.get((c.doc_id, c.seq + d)) for d in range(-n, n + 1)]
            parts = [p for p in parts if p is not None and p.heading == c.heading and p.id not in shown]
            if not parts:
                continue
            shown.update(p.id for p in parts)
            out.append(Hit(Chunk(c.id, c.doc_id, c.doc, c.lang, c.heading, "\n\n".join(p.text for p in parts),
                                 parts[0].seq, parts[0].page), h.cosine, h.score))
        return out

    def _named_entries(self, form: dict[str, str], question: str) -> list:
        """Entries of list passages that are named by a word of the question ("Who is Nandini?"
        -> "Nandini, Young-Queen of Pazluvoor -- ..."), most shared words first, at most
        `named_entries`. Candidates for the reranker like any other: a name that many scenes
        mention can keep its own line in the list of characters out of both searches.

        Measured 2026-12-07: of 375 recorded test questions, 18 get different passages with
        this step, nearly all gaining the asked-about person's own entry; reranking takes the
        same time (110 ms median, one to six more candidates). Those 18 and 7 more "who is
        ...?" questions, three times each (57 answerable answers, keyword-judged): without
        44 right, 9 declined, 4 wrong; with 55, 1, 1. The 18 answers to questions the files
        do not answer were declined both ways. "நந்தினி யார்?" went from declined 3 of 3 to
        answered 3 of 3, "Who is Vanathi?" from her father's name to her own entry."""
        limit = self.settings.named_entries
        if limit <= 0 or self.kb is None:
            return []
        with self.kb._lock:
            lists = [c for c in self.kb.chunks if c.text.count(" -- ") >= 3]
        words = {lang: naming_words(text) for lang, text in form.items()}
        found = []
        for c in lists:
            asked = words.get(c.lang) or words.setdefault("", naming_words(question))
            if not asked:
                continue
            parts = entries_of(c.text, self.glossary.names(c.doc) if self.glossary is not None else None)
            if len(parts) < 2:
                continue
            for i, part in enumerate(parts):
                n = named_by(asked, part)
                if n:
                    found.append((n, Hit(Chunk(f"{c.id}#{i}", c.doc_id, c.doc, c.lang, c.heading, part), 0.0, 0.0)))
        found.sort(key=lambda f: -f[0])
        return [h for _, h in found[:limit]]

    async def voices(self) -> list[dict]:
        await self.parler.probe()
        return self.parler.voices + [MMS_VOICE]

    async def default_voice(self) -> str:
        ids = [v["id"] for v in await self.voices()]
        want = self.settings.voice
        if want in ids:
            return want
        return self.parler.default if self.parler.voices else "mms"

    async def speak(self, text: str, voice: str) -> AsyncIterator[tuple[np.ndarray, int]]:
        """Audio for one sentence as (chunk, sample_rate) pieces. Falls back to the MMS
        floor if the Parler voice server is unreachable, so the agent is never silent."""
        if voice != "mms":
            sent = False
            try:
                async for chunk in self.parler.stream(text, voice):
                    sent = True
                    yield chunk, self.parler.sample_rate
                return
            except httpx.HTTPError as exc:
                log.warning("Parler voice %r failed (%s)%s", voice, exc,
                            "" if sent else "; using MMS for this sentence")
                if sent:
                    return
        wav = await asyncio.to_thread(self.tts.synthesize, text)
        yield wav, self.tts.sample_rate
