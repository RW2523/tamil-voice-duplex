"""Barge-in echo guard — port of EchoMind's `BargeInEchoGuard` + `SpeechOnsetDetector`.

Decides whether the always-open mic heard the USER start talking, or only the
agent's own voice leaking back through the speakers. Two cheap guards on top of
the browser's echo cancellation:
  * a stricter onset bar while the agent is audibly speaking, and
  * ignoring a transcript whose latest words are mostly what the agent has said.
While the agent is only thinking nothing is playing, so the normal bar applies.

Tamil adaptations: tokenisation keeps Tamil vowel signs inside a word, and the
"did the agent say this word" test is fuzzy, because Tamil is agglutinative and
ASR spells the same spoken word with different sandhi/suffix forms than the TTS text.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np


def words(text: str) -> list[str]:
    """Lower-cased word tokens; combining marks stay attached to their word."""
    out: list[str] = []
    cur: list[str] = []
    for ch in text.lower():
        if ch in "'’,":
            continue
        if ch.isalnum() or unicodedata.category(ch).startswith("M"):
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


@dataclass(frozen=True)
class SpeechOnsetDetector:
    """A new utterance has begun only after a minimum of real words."""
    min_words: int = 1
    min_chars: int = 4

    def detected(self, transcript: str) -> bool:
        t = transcript.strip()
        return len(t) >= self.min_chars and len(words(t)) >= self.min_words


def _similar(a: str, b: str, threshold: float) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) >= 4 and (a.startswith(b[:4]) and b.startswith(a[:4])):
        return True                                   # same stem, different suffix
    return SequenceMatcher(None, a, b).ratio() >= threshold


def _trigrams(text: str) -> set[str]:
    """Character trigrams of the text with spaces and punctuation removed."""
    flat = "".join(words(text))
    return {flat[i:i + 3] for i in range(max(0, len(flat) - 2))}


@dataclass
class BargeInEchoGuard:
    quiet_onset: SpeechOnsetDetector = field(default_factory=SpeechOnsetDetector)
    speaking_onset: SpeechOnsetDetector = field(
        default_factory=lambda: SpeechOnsetDetector(min_words=2, min_chars=8))
    recent_word_count: int = 6
    echo_share: float = 2.0 / 3.0
    fuzzy: float = 0.75
    # Share of the recent words' character trigrams that also occur in the agent's
    # speech. The ASR hears the agent's long sentences with different word breaks and
    # spellings ("தனி நாட்டின்" for "தனினாட்டின்"), which defeats word-by-word matching
    # but barely changes the trigrams. Unrelated Tamil speech overlaps well below this.
    echo_trigram_share: float = 0.45
    wary_trigram_share: float = 0.30      # once this candidate has already looked like echo

    def is_user_onset(self, partial: str, agent_speech: str, wary: bool = False) -> bool:
        """`agent_speech`: what the agent has said aloud so far ("" while thinking).
        `wary`: earlier checks of this same stretch of sound were judged to be echo."""
        said = set(words(agent_speech))
        if not said:
            return self.quiet_onset.detected(partial)
        if not self.speaking_onset.detected(partial):
            return False
        recent = words(partial)[-self.recent_word_count:]
        if not recent:
            return False
        echoed = sum(1 for w in recent if any(_similar(w, s, self.fuzzy) for s in said))
        if echoed / len(recent) >= self.echo_share:
            return False
        grams = _trigrams(" ".join(recent))
        limit = self.wary_trigram_share if wary else self.echo_trigram_share
        if grams and len(grams & _trigrams(agent_speech)) / len(grams) >= limit:
            return False
        return True


# --------------------------------------------------------------------------- audio check
def _envelope(x: np.ndarray, hop: int = 320) -> np.ndarray:
    """Loudness per 20 ms (RMS), the rhythm of the speech."""
    n = x.size // hop
    return np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) if n else np.zeros(0, dtype=np.float32)


def echo_correlation(mic: np.ndarray, reference: np.ndarray, hop: int = 320) -> float:
    """How closely the mic's loudness pattern follows the audio the agent is playing
    (0..1), searched over the unknown playback delay. `reference` must cover the mic
    window plus slack on both sides. The agent's own voice coming back through the
    speakers follows it closely; a person talking has a rhythm of their own. This is
    independent of what the ASR makes of the sound."""
    m, r = _envelope(mic, hop), _envelope(reference, hop)
    if m.size < 25 or r.size < m.size or float(r.max(initial=0.0)) < 1e-4:
        return 0.0
    m = m - m.mean()
    mn = float(np.linalg.norm(m))
    if mn < 1e-6:
        return 0.0
    best = 0.0
    for lag in range(r.size - m.size + 1):
        w = r[lag: lag + m.size]
        w = w - w.mean()
        wn = float(np.linalg.norm(w))
        if wn > 1e-6:
            best = max(best, float(m @ w) / (mn * wn))
    return best
