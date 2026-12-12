"""Turn endpointing — EchoMind's `TurnEndpointer`, driven by VAD frames.

EchoMind's floor is transcript quiescence ("speech seen, then the transcript
stays unchanged for holdInterval") with `SpeechDetector` VAD as the on-device
upgrade. Here the ASR is an offline model, so the VAD is the primary signal:
once speech has been heard and `hold_ms` of silence follows, the turn ends.

`UtteranceTracker` is the pure frame-level logic shared by the listening turn
and the barge-in monitor; it is fed one VAD probability per 32 ms frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

FRAME = 512                 # samples @ 16 kHz = 32 ms (Silero VAD window)
FRAME_MS = 32.0


@dataclass
class EndpointConfig:
    start_prob: float = 0.55     # frame counts as speech at/above this
    end_prob: float = 0.35       # hysteresis: speech continues above this
    start_frames: int = 3        # ~96 ms of consecutive speech opens an utterance
    preroll_ms: int = 320        # audio kept from before the trigger
    hold_ms: int = 700           # EchoMind: speech ended + ~700 ms hold -> end of turn
    eager_ms: int = 280          # start ASR speculatively this far into the silence
    min_speech_ms: int = 220     # shorter than this is a click/cough, not a turn
    max_utterance_s: float = 30.0


class UtteranceTracker:
    """Collects one utterance from a stream of (frame, speech-probability)."""

    def __init__(self, cfg: EndpointConfig) -> None:
        self.cfg = cfg
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, int(cfg.preroll_ms / FRAME_MS)))
        self.reset()

    def reset(self, keep_preroll: bool = True) -> None:
        self.active = False
        self.frames: list[np.ndarray] = []
        self.voiced_ms = 0.0
        self.silence_ms = 0.0
        self._run = 0
        self._speaking = False
        if not keep_preroll:
            self._preroll.clear()

    def push(self, frame: np.ndarray, prob: float) -> str | None:
        """Returns 'start' when an utterance opens, 'resume' when speech resumes
        after a pause, else None. Query `silence_ms` / `voiced_ms` afterwards."""
        c = self.cfg
        if not self.active:
            self._preroll.append(frame)
            self._run = self._run + 1 if prob >= c.start_prob else 0
            if self._run >= c.start_frames:
                self.active = True
                self._speaking = True
                self.frames = list(self._preroll)
                self.voiced_ms = self._run * FRAME_MS
                self.silence_ms = 0.0
                self._preroll.clear()
                return "start"
            return None

        self.frames.append(frame)
        is_speech = prob >= (c.end_prob if self._speaking else c.start_prob)
        if is_speech:
            event = "resume" if self.silence_ms >= c.eager_ms else None
            self._speaking = True
            self.voiced_ms += FRAME_MS
            self.silence_ms = 0.0
            return event
        self._speaking = False
        self.silence_ms += FRAME_MS
        return None

    @property
    def should_eager_transcribe(self) -> bool:
        return self.active and self.silence_ms >= self.cfg.eager_ms

    @property
    def should_end_turn(self) -> bool:
        if not self.active:
            return False
        too_long = len(self.frames) * FRAME_MS / 1000.0 >= self.cfg.max_utterance_s
        return self.silence_ms >= self.cfg.hold_ms or too_long

    @property
    def is_real_speech(self) -> bool:
        return self.voiced_ms >= self.cfg.min_speech_ms

    def audio(self) -> np.ndarray:
        if not self.frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.frames)
