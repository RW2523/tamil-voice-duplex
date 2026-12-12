"""VoiceSession — the duplex state machine, after EchoMind's `VoiceSessionController`.

    idle -> listening -> thinking -> speaking -> listening -> ...
                 ^           |           |
                 +-----------+-----------+   barge-in / cancel from ANY state

Two loops run at the same time, which is what makes it full duplex:

  LISTEN LOOP  (`feed`)   The mic never closes. Every 32 ms frame goes through the
                          VAD. While LISTENING it endpoints the user's turn; while
                          THINKING/SPEAKING the same frames drive the barge-in
                          monitor (EchoMind's `BargeInMonitor` + `BargeInEchoGuard`).

  SPEAK LOOP   (`_answer`) A producer streams LLM tokens through the sentence
                          chunker; a consumer synthesises and ships each sentence
                          as it completes (EchoMind's `SentenceFeed`), so sentence 1
                          is audible while sentence 3 is still being generated.

Concurrency contract (same as EchoMind): every async step re-checks `epoch`
after each await. Barge-in, cancel and each new turn bump it, so a step that
resumes into a superseded turn touches neither state nor speaker. A sentence
that finishes synthesising after an interruption is dropped, never played
(EchoMind's `SpeechPlaybackGate`).
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import aclosing
from enum import Enum
from typing import Any, Callable

import numpy as np

from .chunker import SentenceChunker
from .config import Settings, chat_system_prompt, llm_backends
from .echo_guard import BargeInEchoGuard, echo_correlation
from .endpointer import FRAME, FRAME_MS, EndpointConfig, UtteranceTracker
from .followup import Thread
from .models import ModelHub, SileroVAD, StreamingLLM
from .ragprompt import CUE, REFUSAL, SORRY, bad_answer, build_messages, is_refusal, says_nothing, second_look, talk_messages
from .textnorm import for_speech, is_speakable, strip_reasoning

log = logging.getLogger("duplex.session")
BARGE_WINDOW = 6 * 16000                 # samples of the candidate that the echo check listens to
ECHO_WINDOW = 3 * 16000                  # samples compared against the audio being played
ECHO_SLACK_S = 1.5                       # playback delay searched on either side
ECHO_CORRELATION = 0.6                   # at/above this the mic is hearing the agent itself


async def _silence():
    yield np.zeros(1600, dtype=np.float32), 16000


class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class VoiceSession:
    def __init__(self, hub: ModelHub, settings: Settings,
                 emit: Callable[[Any], None]) -> None:
        """`emit(obj)` queues one outbound item: a dict (JSON event) or bytes (PCM16)."""
        self.hub = hub
        self.s = settings
        self._emit = emit
        self.state = State.IDLE
        self.epoch = 0
        self.history: list[dict] = []
        self.backends = llm_backends()
        self.llm = StreamingLLM(self.backends[settings.llm])
        self.voice = "mms"                               # set by the server once voices are known
        self.lang = settings.language                    # conversation language: "ta" | "en"
        self._thread = Thread()                          # what carries over from question to question
        self.vad = SileroVAD()
        self.tracker = UtteranceTracker(EndpointConfig(hold_ms=settings.hold_ms))
        self.guard = BargeInEchoGuard()

        self._buf = np.zeros(0, dtype=np.float32)
        self._tasks: set[asyncio.Task] = set()
        self._turn_task: asyncio.Task | None = None
        self._eager: asyncio.Task | None = None
        self._partial: asyncio.Task | None = None
        self._last_partial_ms = 0.0
        self._barge_task: asyncio.Task | None = None
        self._barge_checked_ms = 0.0
        self._barge_onset = 0.0                          # when the barge candidate began
        self._barge_rejections = 0                       # echo verdicts on the current candidate
        self._audio16: dict[int, np.ndarray] = {}        # shipped audio at 16 kHz, by id
        self._playing: list[tuple[float, np.ndarray]] = []   # (start time, audio) actually played
        self._pending_audio: np.ndarray | None = None   # endpointed, not yet transcribed
        self._carry = ""                                 # user words from a turn cut off unheard
        self._sent: dict[int, str] = {}                  # sentence id -> text shipped this turn
        self._started: list[int] = []                    # ids whose playback began (client report)
        self._ended: set[int] = set()                    # ids whose playback finished
        self._last_id: int | None = None
        self._playback_done = asyncio.Event()
        self._m: dict[str, float] = {}
        self._failed = False                             # this turn ended in the apology line
        self.last_active = time.monotonic()              # last time the caller started, spoke or typed

    # ------------------------------------------------------------------ helpers
    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.state = state
            self._emit({"type": "state", "state": state.value})

    def _claim_turn(self) -> int:
        self.epoch += 1
        return self.epoch

    def _cancel(self, task: asyncio.Task | None) -> None:
        if task is not None and not task.done():
            task.cancel()

    def _agent_speech(self) -> str:
        """Echo reference for the barge monitor: everything shipped to the speaker
        this turn ("" while the agent is only thinking)."""
        return " ".join(v for v in self._sent.values() if v)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Enter continuous conversation (EchoMind `startConversation`)."""
        if self.state is not State.IDLE:
            return
        self.tracker.reset(keep_preroll=False)
        self.vad.reset()
        self.last_active = time.monotonic()
        self._set_state(State.LISTENING)

    def stop(self) -> None:
        """Abort from any state: stop STT + TTS + generation (EchoMind `cancel`)."""
        self.epoch += 1
        self._cancel(self._turn_task)
        self._cancel(self._eager)
        self._cancel(self._barge_task)
        self._eager = self._barge_task = None
        self._pending_audio = None
        self._carry = ""
        self.tracker.reset(keep_preroll=False)
        self._emit({"type": "stop"})
        self._set_state(State.IDLE)

    def reset_history(self) -> None:
        self.history.clear()
        self._thread.clear()
        self._carry = ""

    async def set_llm(self, name: str) -> bool:
        if name not in self.backends:
            return False
        await self.llm.aclose()
        self.llm = StreamingLLM(self.backends[name])
        self._emit({"type": "llm", "name": name, "label": self.backends[name].label})
        return True

    def set_lang(self, lang: str) -> None:
        """Switch the conversation language: what the ASR listens for, and what the
        agent answers in. Documents in either language stay searchable."""
        if lang in ("ta", "en"):
            self.lang = lang
            self._emit({"type": "lang", "name": lang})

    def _voice_now(self) -> str:
        # The MMS voice reads Tamil script only; in English mode use a Parler voice if there is one.
        if self.lang == "en" and self.voice == "mms" and self.hub.parler.voices:
            return self.hub.parler.default
        return self.voice

    def set_voice(self, voice: str) -> None:
        self.voice = voice
        self._emit({"type": "voice", "name": voice})

    async def close(self) -> None:
        self.epoch += 1
        for t in list(self._tasks):
            t.cancel()
        await self.llm.aclose()

    # ================================================================== LISTEN LOOP
    def feed(self, pcm16: bytes) -> None:
        """Mic audio in (16 kHz mono PCM16). Called for every packet, in every state."""
        x = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, x]) if self._buf.size else x
        while self._buf.size >= FRAME:
            frame, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            if self.state is State.IDLE:
                continue
            event = self.tracker.push(frame, self.vad.prob(frame))
            if self.state is State.LISTENING:
                self._listen_step(event)
            else:
                self._barge_step(event)

    def _listen_step(self, event: str | None) -> None:
        t = self.tracker
        if event == "start":
            self._last_partial_ms = 0.0
            self._emit({"type": "speech_start"})
        elif event == "resume":
            # The user paused and went on: the speculative transcript is stale.
            self._cancel(self._eager)
            self._eager = None
        if not t.active:
            return
        if t.should_end_turn:
            if t.is_real_speech:
                self._end_turn()
            else:                                   # a click or a cough, not a turn
                self._cancel(self._eager)
                self._eager = None
                t.reset()
            return
        if t.should_eager_transcribe:
            # Start ASR during the hold so the transcript is ready the moment the
            # endpoint fires; the hold then costs no extra latency.
            if self._eager is None and t.is_real_speech:
                self._eager = self._spawn(self.hub.transcribe(t.audio(), self.lang))
            return
        elapsed = len(t.frames) * FRAME_MS
        if (self.s.partial_every_ms and self._partial is None
                and elapsed - self._last_partial_ms >= self.s.partial_every_ms):
            self._last_partial_ms = elapsed
            self._partial = self._spawn(self._live_caption(self.epoch, t.audio()))

    async def _live_caption(self, turn: int, audio: np.ndarray) -> None:
        try:
            text = await self.hub.transcribe(audio, self.lang)
            if turn == self.epoch and self.state is State.LISTENING and text:
                self._emit({"type": "user_partial", "text": text})
        finally:
            self._partial = None

    def _end_turn(self) -> None:
        """Endpoint reached (EchoMind `autoFinishTurn`): freeze the utterance, answer it."""
        turn = self._claim_turn()
        audio = self.tracker.audio()
        eager, self._eager = self._eager, None
        self.tracker.reset()
        self._pending_audio = audio
        self._m = {"t0": time.perf_counter(), "audio_s": round(audio.size / 16000, 2)}
        self._set_state(State.THINKING)
        self._turn_task = self._spawn(self._run_turn(turn, audio, eager))

    # ------------------------------------------------------------------ barge-in
    def _barge_step(self, event: str | None) -> None:
        """While the agent thinks/speaks, watch the open mic for the user starting to
        talk. Stage 1: VAD onset (cheap) -> duck the agent's volume. Stage 2: ASR the
        candidate and let the echo guard decide whether it is the user or the agent's
        own voice leaking back."""
        t = self.tracker
        if event == "start":
            self._barge_checked_ms = 0.0
            self._barge_rejections = 0
            self._barge_onset = time.perf_counter() - t.voiced_ms / 1000.0
            self._emit({"type": "duck"})
        if not t.active or self._barge_task is not None:
            return
        over = t.should_end_turn
        gap = self.s.barge_recheck_ms if self._barge_checked_ms else 0.0
        due = t.voiced_ms >= self.s.barge_min_ms and t.voiced_ms - self._barge_checked_ms >= gap
        if due or (over and t.is_real_speech and t.voiced_ms > self._barge_checked_ms):
            self._barge_checked_ms = t.voiced_ms
            # Judge only the last few seconds. An interruption is recent by definition, and
            # the ASR turns a long stretch of quiet echo into gibberish that no longer
            # resembles what the agent said.
            self._barge_task = self._spawn(
                self._check_barge(self.epoch, t.audio()[-BARGE_WINDOW:], time.perf_counter()))
        elif over:
            t.reset()
            self._emit({"type": "unduck"})

    def _played_between(self, t0: float, t1: float) -> np.ndarray:
        """The agent audio that was coming out of the speaker between two instants."""
        ref = np.zeros(max(0, int((t1 - t0) * 16000)), dtype=np.float32)
        for start, wav in self._playing:
            i = int((start - t0) * 16000)
            a, b = max(i, 0), min(i + wav.size, ref.size)
            if b > a:
                ref[a:b] = wav[a - i: b - i]
        return ref

    async def _check_barge(self, turn: int, audio: np.ndarray, heard_at: float) -> None:
        # First the sound itself: does the mic follow what the speaker is playing?
        mic = audio[-ECHO_WINDOW:]
        ref = self._played_between(heard_at - mic.size / 16000 - ECHO_SLACK_S, heard_at + 0.3)
        corr = echo_correlation(mic, ref)
        if corr >= ECHO_CORRELATION:
            self._barge_task = None
            self._barge_rejections += 1
            log.info("barge candidate rejected (follows the playback, correlation %.2f)", corr)
            self._emit({"type": "barge_rejected", "text": "", "echo": round(corr, 2)})
            return
        try:
            text = await self.hub.transcribe(audio, self.lang)
        finally:
            self._barge_task = None
        if turn != self.epoch or self.state not in (State.THINKING, State.SPEAKING):
            return
        if self.guard.is_user_onset(text, self._agent_speech(), wary=self._barge_rejections >= 2):
            log.info("barge-in accepted (playback correlation %.2f): heard %r | agent said %r",
                     corr, text[-120:], self._agent_speech()[-300:])
            self._barge_in(text)
        else:
            self._barge_rejections += 1
            log.info("barge candidate rejected (words match the agent or too short, correlation %.2f): %r", corr, text)
            self._emit({"type": "barge_rejected", "text": text})

    def interrupt(self) -> None:
        """Manual interrupt (EchoMind's hand button)."""
        if self.state in (State.THINKING, State.SPEAKING):
            self._barge_in("")

    def _barge_in(self, text: str) -> None:
        """EchoMind `performBargeIn`: supersede the speaking turn, stop TTS and
        generation, and continue straight into a fresh listening turn."""
        heard = [self._sent[i] for i in self._started if self._sent.get(i)]
        # Speech that resumes right after the endpoint is the user finishing their
        # thought after a pause, not an interruption: answer the whole thing once.
        resumed = (text and "t0" in self._m
                   and (self._barge_onset - self._m["t0"]) * 1000.0 <= self.s.merge_window_ms)
        self.epoch += 1
        self._cancel(self._turn_task)
        self._emit({"type": "stop"})                       # client flushes its speaker queue
        if resumed and self._pending_audio is None:
            if self.history and self.history[-1]["role"] == "user":
                self._carry = self.history.pop()["content"]
        elif heard:
            # Remember only what the user actually heard before cutting in.
            self.history.append({"role": "assistant", "content": " ".join(heard) + " …"})
        elif self._pending_audio is not None:
            # Cut in before the last utterance was even transcribed: they were still
            # talking. Put that audio back in front of what they are saying now.
            self.tracker.frames.insert(0, self._pending_audio)
        elif self.history and self.history[-1]["role"] == "user":
            # Cut in before a single word was played: fold the earlier words into the next turn.
            self._carry = self.history.pop()["content"]
        self._pending_audio = None
        self._sent, self._started = {}, []
        self._last_partial_ms = len(self.tracker.frames) * FRAME_MS
        self._emit({"type": "barge_in", "text": text, "continuation": bool(self._carry)})
        self._set_state(State.LISTENING)
        # The tracker keeps its audio: the interrupting words open the new utterance.

    # ================================================================== SPEAK LOOP
    async def _run_turn(self, turn: int, audio: np.ndarray, eager: asyncio.Task | None) -> None:
        try:
            text = await eager if eager is not None else await self.hub.transcribe(audio, self.lang)
            if turn != self.epoch:
                return
            self._pending_audio = None
            self._m["asr_ms"] = self._ms()
            text = f"{self._carry} {text}".strip()
            self._carry = ""
            if not self.guard.quiet_onset.detected(text):
                self._emit({"type": "user_final", "text": ""})
                self._set_state(State.LISTENING)
                return
            self._emit({"type": "user_final", "text": text})
            self.last_active = time.monotonic()
            await self._answer(text, turn)
        except asyncio.CancelledError:
            raise
        except Exception:                                   # never leave the session stuck
            log.exception("turn failed")
            self._emit({"type": "error", "message": "Something went wrong with that turn. Please say it again."})
            if turn == self.epoch:
                self._set_state(State.LISTENING)

    async def _run_typed(self, text: str, turn: int) -> None:
        try:
            await self._answer(text, turn)
        except asyncio.CancelledError:
            raise
        except Exception:                                   # as for a spoken turn: never stuck on "thinking"
            log.exception("typed turn failed")
            self._emit({"type": "error", "message": "Something went wrong with that question. Please ask it again."})
            if turn == self.epoch:
                self._set_state(State.LISTENING)

    def submit_text(self, text: str) -> None:
        """Typed input joins the same conversation as spoken turns (EchoMind: one
        conversation, two input modes)."""
        text = text.strip()
        if not text:
            return
        turn = self._claim_turn()
        self._cancel(self._turn_task)
        self._emit({"type": "stop"})
        self.tracker.reset()
        self._pending_audio = None
        self._m = {"t0": time.perf_counter(), "audio_s": 0.0, "asr_ms": 0.0}
        self._set_state(State.THINKING)
        self._emit({"type": "user_final", "text": text})
        self.last_active = time.monotonic()
        self._turn_task = self._spawn(self._run_typed(text, turn))

    async def _messages(self) -> tuple[list[dict], list, dict, Callable[[list], list[dict]] | None]:
        """Prompt for the latest question. With documents in the knowledge base the
        question is answered from the passages that match it (RAG); with an empty
        knowledge base the agent simply chats. The last item writes the same prompt
        over the passages in another arrangement (None when there are none)."""
        question = self.history[-1]["content"]
        earlier = self.history[-2 * self.s.history_turns - 1:-1]
        t = time.perf_counter()
        info: dict = {}
        hits = await self.hub.retrieve(question, earlier, self.lang, self._thread, info)
        if hits:
            self._m["search_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
            if "translate_ms" in info:
                self._m["translate_ms"] = info["translate_ms"]
            if "standalone" in info:
                self._m["standalone"] = info["standalone"]

            if self.hub.no_match(hits, question):
                # Small talk, or a question the documents cannot answer: no passages are shown.
                info["no_match"] = True
                return talk_messages(self.llm.backend, question, self.lang), hits, info, None

            def prompt(passages: list, hint: str = "") -> list[dict]:
                # Earlier questions go along, earlier answers do not: with its own previous
                # answer in view the model tends to say it again instead of answering.
                return build_messages(self.llm.backend, info.get("respelled") or question, passages, earlier, self.lang,
                                      info.get("translated", ""),
                                      self.hub.shown_passages(passages, self.lang), info.get("standalone", ""),
                                      context="question", follow=info.get("follow"), hint=hint,
                                      relations=self.s.relation_examples)
            return prompt(hits), hits, info, prompt
        msgs: list[dict] = []
        if self.llm.backend.system_prompt:
            msgs.append({"role": "system", "content": chat_system_prompt(self.lang)})
        return msgs + earlier + [self.history[-1]], [], {}, None

    async def _answer(self, question: str, turn: int) -> None:
        self.history.append({"role": "user", "content": question})
        self._failed = False
        self._sent, self._started, self._ended, self._last_id = {}, [], set(), None
        self._audio16, self._playing = {}, []
        self._playback_done.clear()
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        producer = self._spawn(self._produce(turn, sentences))
        sid, seconds = 0, 0.0
        try:
            while True:
                sentence = await sentences.get()
                if sentence is None or turn != self.epoch:
                    break
                spoken = for_speech(sentence, self.lang)
                if not is_speakable(spoken):
                    continue
                # The always-loaded voice reads Tamil script only. With the voice server down an
                # English answer can only be shown: a moment of silence carries its text.
                mute = self.lang == "en" and self._voice_now() == "mms"
                if mute and not seconds:
                    self._emit({"type": "error", "message": "The English voice is not available right now; the answer is shown as text."})
                first = True
                async with aclosing(_silence() if mute else self.hub.speak(spoken, self._voice_now())) as pieces:
                    async for wav, sr in pieces:            # streamed: sent while still generating
                        if turn != self.epoch:              # playback gate: stale audio is dropped
                            break
                        if wav.size == 0:
                            continue
                        sid += 1
                        self._sent[sid] = spoken if first else ""
                        seconds += wav.size / sr
                        if self.state is State.THINKING:
                            self._m["first_audio_ms"] = self._ms()
                            self._set_state(State.SPEAKING)
                            self._emit({"type": "metrics", **self._metrics()})
                        self._emit({"type": "audio", "id": sid, "turn": turn, "sr": sr,
                                    "text": spoken if first else "", "cont": not first,
                                    "samples": int(wav.size)})
                        self._emit((np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes())
                        n16 = int(wav.size * 16000 / sr)
                        self._audio16[sid] = wav if sr == 16000 else np.interp(
                            np.linspace(0, wav.size - 1, n16), np.arange(wav.size), wav).astype(np.float32)
                        first = False
                if turn != self.epoch:
                    break
            if turn != self.epoch:
                return
            if sid:
                self._last_id = sid
                self._emit({"type": "audio_end", "id": sid, "turn": turn})
                if sid not in self._ended:
                    try:                                    # wait until the speaker is done
                        await asyncio.wait_for(self._playback_done.wait(), timeout=seconds + 4.0)
                    except asyncio.TimeoutError:
                        log.warning("no playback-end report from client; continuing")
        finally:
            self._cancel(producer)
        if turn != self.epoch:
            return
        answer = "" if self._failed else " ".join(v for v in self._sent.values() if v)
        if answer:
            self.history.append({"role": "assistant", "content": answer})
            if self.lang == "ta" and self._thread.last_hits:
                # A follow-up will need this exchange in English; have it ready by then.
                self._spawn(self.hub.english_of([question, answer], self._thread.english))
        else:
            self.history.pop()                              # nothing was said, or only the apology: forget the question
        self._emit({"type": "turn_end", "turn": turn})
        self._sent, self._started = {}, []
        # Open a CLEAN listen turn (EchoMind `stopBargeMonitor` -> `beginListenTurn`): a
        # barge candidate still open here is the tail of the agent's own voice, and
        # carrying it over would make the agent answer itself.
        self.tracker.reset()
        self._emit({"type": "unduck"})
        self._set_state(State.LISTENING)

    def _bad_output(self, text: str, hits: list) -> str:
        """Why the answer written so far must not be spoken ("" if it looks like an answer)."""
        return bad_answer(text, bool(hits), self.lang, [m["content"] for m in self.history if m["role"] == "user"])

    async def _produce(self, turn: int, out: asyncio.Queue) -> None:
        """LLM tokens -> complete sentences, the moment each one finishes."""
        text = ""
        said: list[str] = []                                # sentences of this answer handed to the voice
        reading: asyncio.Task | None = None                 # the second reader, at work while the answer is written
        try:
            messages, hits, info, prompt = await self._messages()
            if turn != self.epoch:
                return
            refused: list[str] = []                         # first sentences the check turned down
            around: list[str] = []                          # the second reading, once an answer is to be written around it
            question = self.history[-1]["content"]
            if hits and not info.get("no_match"):
                reading = self.hub.start_reading(question, info, hits, self.lang)

            async def release(sentence: str, first: bool) -> bool:
                """Hands a finished sentence to the voice, after a second opinion on it when the
                answer comes from documents (duplex/check.py). False: it is not written in the
                passages and must not be spoken. For the first sentence that rejects the answer;
                for a later one the answer simply ends before it."""
                if not first and info.get("name_alone"):
                    return False                            # the answer was cut down to the name: nothing follows it
                if not first and hits and not info.get("no_match") and said and is_refusal(said[0], self.lang):
                    # The answer opened by saying the documents do not have it. Whatever follows
                    # ("... It mentions she is over seventy.") is a guess added to a decline.
                    return False
                if hits and not info.get("no_match"):
                    # Names as the documents spell them, before the sentence is checked and spoken.
                    sentence = self.hub.respell_answer(sentence, info, hits, question, self.lang)
                    if first and not around and not refused and is_refusal(sentence, self.lang):
                        # A decline, though the second reader may have found the answer: if
                        # further readings bear that out, it is written out instead.
                        taken = await self.hub.after_decline(question, info, hits, self.lang, reading)
                        if info.get("readers"):
                            self._m["readers"] = info["readers"]
                        if taken and turn == self.epoch:
                            log.info("declined, but the readings give %r", taken[:80])
                            around.append(taken)
                            return False
                        if info.get("more") and turn == self.epoch:
                            # Not said yet: the passages rated next are read first (`rag_more`).
                            info["held_decline"] = True
                            return False
                    elif first and is_refusal(sentence, self.lang) and info.get("more") and turn == self.epoch:
                        info["held_decline"] = True         # a second attempt that declines: the next passages first
                        return False
                    elif first and around and is_refusal(sentence, self.lang):
                        sentence = REFUSAL[self.lang]       # declined again, in its own words: say the plain line
                    elif first and around:
                        # Written around a reading that is just a name: the question's words and
                        # the name, or the name alone (glossary.name_alone). After a decline the
                        # sentence as written is checked first (ModelHub.matches_reading).
                        plain = self.hub.name_alone(sentence, around[0], question, info, self.lang)
                        if plain != sentence:
                            log.info("answer cut down to the name: %r -> %r", sentence[:80], plain)
                            if str(info.get("readers", "")).startswith("declined"):
                                if not await self.hub.matches_reading(question, info, hits, self.lang, sentence, around[0]):
                                    log.info("answer rejected by the check: %r", sentence[:120])
                                    refused.append(sentence.strip())
                                    return False
                                info["name_checked"] = True     # the name alone is not asked about again
                            sentence, info["name_alone"] = plain, True
                # (Small talk is not checked: nothing it says is meant to be in the passages.)
                if hits and not info.get("no_match") and not is_refusal(sentence, self.lang) \
                        and (first or self.s.check_every_sentence):
                    if first and sentence.strip() in refused:   # the same answer again: no need to ask twice
                        return False
                    t0 = time.perf_counter()
                    if first and says_nothing(question, sentence):
                        verdict = False                     # the question's own words given back
                    elif not first:
                        verdict = await self.hub.answer_supported(question, info, hits, self.lang, sentence, " ".join(said))
                    elif around and info.get("name_checked"):
                        verdict = True                      # checked above, as it was written
                    elif around:                            # written around the second reading: it must say that
                        verdict = await self.hub.matches_reading(question, info, hits, self.lang, sentence, around[0])
                    else:
                        verdict, taken = await self.hub.first_verdict(question, info, hits, self.lang, sentence, reading)
                        if taken:
                            around.append(taken)
                    if first and verdict is not None:
                        self._m["check_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                        self._m["checked"] = "supported" if verdict else "rejected"
                        if info.get("readers"):
                            self._m["readers"] = info["readers"]
                    if verdict is False:
                        log.info("%s rejected by the check: %r", "answer" if first else "later sentence", sentence[:120])
                        if first:
                            refused.append(sentence.strip())
                        else:
                            self._m["trimmed"] = True
                        return False
                self._m.setdefault("first_sentence_ms", self._ms())
                said.append(sentence)
                out.put_nowait(sentence)
                return True

            async def write(messages: list[dict]) -> tuple[str, str]:
                """One answer, spoken sentence by sentence as it is written. Returns its text and
                how it ended: "done"; "rejected" (the check turned its first sentence down, nothing
                was spoken); "stopped" (interrupted, or long enough)."""
                text, count = "", 0
                for attempt in (0, 1):
                    chunker = SentenceChunker()
                    text, bad = "", ""
                    # Answering from documents: sample cold. The answer is on the page, and a
                    # warm sampler now and then talks itself into "not in my documents".
                    temperature = (self.s.rag_temperature if attempt == 0 else 0.5) if hits else None
                    async with aclosing(self.llm.stream(messages, temperature, self.lang)) as pieces:
                        async for piece in pieces:
                            if turn != self.epoch:
                                return text, "stopped"
                            if not text:
                                self._m.setdefault("first_token_ms", self._ms())
                            text += piece
                            visible = strip_reasoning(text)
                            bad = self._bad_output(visible, hits)
                            if bad:
                                break
                            for sentence in chunker.push(visible):
                                if not await release(sentence, count == 0):
                                    return text, "done" if count else "rejected"
                                count += 1
                            if turn != self.epoch or count >= self.s.max_sentences:   # a spoken reply stays short
                                return text, "stopped"
                    if not bad:
                        tail = chunker.flush()
                        if tail and not await release(tail, count == 0):
                            return text, "done" if count else "rejected"
                        return text, "done"
                    log.info("answer discarded (%s), attempt %d: %r", bad, attempt + 1, text[:80])
                    if count:                               # part of it was already spoken: just stop
                        return text, "stopped"
                    if attempt == 0:                        # nothing spoken yet: ask once more, with a cue
                        messages = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + "\n" + CUE[self.lang]}]
                        self._m["retried"] = bad
                text = REFUSAL[self.lang] if hits else ""    # still wrong: say so instead of reading it out
                if text:
                    out.put_nowait(text)
                return text, "done"

            text, end = await write(messages)
            if end == "rejected" and info.get("readers") == "differ" and prompt is not None and turn == self.epoch:
                # The two readers differ: settle who is right, now that the answering model is free.
                decision, taken = await self.hub.settle(question, info, hits, self.lang)
                self._m["readers"] = info["readers"]
                if turn != self.epoch:
                    return
                if decision == "take":
                    around.append(taken)
                elif decision == "keep":                    # the first answer stands: say its first sentence
                    sentence = info["differ"][0]
                    self._m["checked"] = "supported"
                    self._m.setdefault("first_sentence_ms", self._ms())
                    said.append(sentence)
                    out.put_nowait(sentence)
                    text, end = sentence, "done"
            if end == "rejected" and prompt is not None and turn == self.epoch:
                if around:
                    # The second reader's answer was the better supported one: write it out.
                    self._m["second_attempt"] = "second reading"
                    text, end = await write(prompt(second_look(hits), self.hub.hint_for(around[0], hits, self.lang)))
                elif self.s.second_attempt and info.get("readers") in (None, "", "agree") and not info.get("held_decline"):
                    # A second attempt (see `second_look`): the passages are right more often
                    # than the first answer was. (Not when the second reader found no answer
                    # at all: another wording of it would be turned down the same way.)
                    self._m["second_attempt"] = True
                    text, end = await write(prompt(second_look(hits)))
            if end == "rejected" and info.get("more") and prompt is not None and turn == self.epoch:
                # Declined, or turned down by the check: one more look, at the passages the
                # reranker rated next. What is written from them is checked strictly (the
                # checker's "no" stands), and they are the passages the answer is then from.
                hits = info.pop("more")
                info["strict"] = True
                refused.clear()
                around.clear()
                if reading is not None and not reading.done():
                    reading.cancel()
                reading = None                              # the second reader read the first passages
                self._m["more_passages"] = len(hits)
                log.info("no answer from the first passages: reading the next %d", len(hits))
                text, end = await write(prompt(hits))
            if end == "stopped":
                return
            if end == "rejected":                           # say so instead of the unsupported answer
                text = REFUSAL[self.lang]
                out.put_nowait(text)
            if hits:
                # Show where the answer was looked up, unless the agent declined.
                declined = is_refusal(strip_reasoning(text), self.lang)
                self._thread.last_doc = "" if declined or info.get("no_match") else hits[0].chunk.doc
                # List only passages that plausibly carried the answer: close to the best
                # match, and not at all for small talk (where nothing matches well).
                top = hits[0].score                           # the reranker's 0..1 verdict
                # (Its absolute scores run low on some good matches, so the bar is low: small
                # talk scores around 0.00, a real match anywhere from 0.1 to 1.0.)
                shown = [] if declined or top < 0.03 else [h for h in hits if h.score >= 0.3 * top]
                self._emit({"type": "sources", "turn": turn, "declined": declined, "items": [
                    {"doc": h.chunk.doc, "heading": h.chunk.heading, "lang": h.chunk.lang,
                     "match": round(h.score, 2)} for h in shown]})
        except asyncio.CancelledError:
            raise
        except Exception:
            # A caller on a voice line cannot read an error message: say it, once.
            log.exception("answer failed")
            self._emit({"type": "error", "message": "The answering model is not responding. Please try again in a moment."})
            if turn == self.epoch and not said:             # (after part of an answer, just stop)
                self._failed = True
                out.put_nowait(SORRY[self.lang])
        finally:
            if reading is not None and not reading.done():
                reading.cancel()
            out.put_nowait(None)

    # ------------------------------------------------------------------ client reports
    def playback(self, turn: int, sid: int, event: str) -> None:
        """The client reports what actually came out of the speaker."""
        if turn != self.epoch:
            return
        if event == "start" and sid not in self._started:
            self._started.append(sid)
            wav = self._audio16.pop(sid, None)
            if wav is not None:                               # reference for the echo check
                self._playing.append((time.perf_counter(), wav))
                del self._playing[:-80]
        elif event == "end":
            self._ended.add(sid)
            if self._last_id is not None and sid >= self._last_id:
                self._playback_done.set()

    # ------------------------------------------------------------------ metrics
    def _ms(self) -> float:
        return round((time.perf_counter() - self._m["t0"]) * 1000.0, 1)

    def _metrics(self) -> dict:
        m = {k: v for k, v in self._m.items() if k != "t0"}
        m["hold_ms"] = self.s.hold_ms
        m["speech_end_to_audio_ms"] = round(self.s.hold_ms + m.get("first_audio_ms", 0.0), 1)
        m["llm"] = self.llm.backend.name
        m["voice"] = self.voice
        m["lang"] = self.lang
        return m
