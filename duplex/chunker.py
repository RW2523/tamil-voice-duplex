"""Sentence chunker — port of EchoMind's `SentenceChunker.swift`.

Turns a growing (cumulative) answer stream into complete sentences the moment
each one finishes, so TTS speaks sentence 1 while the LLM is still generating
sentence 3. Pure and deterministic: fed cumulative snapshots, it returns only
the *newly* completed sentences and holds the trailing partial until `flush()`.

Tamil adaptations on top of the Swift original:
  * a newline is a boundary (chat models often break lines instead of using '.'),
  * Tamil honorific abbreviations (திரு. / டாக்டர். / ரூ.) do not end a sentence,
  * an over-long clause is soft-split at a comma so the first audio is not held
    back by one very long Tamil sentence.
"""
from __future__ import annotations

TERMINATORS = {".", "!", "?", "…", "।"}
CLOSERS = {'"', ")", "'", "”", "’"}
TITLES = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no", "fig", "al", "approx",
    "திரு", "திருமதி", "டாக்டர்", "ரூ", "எ", "கா",
}
# English letter names in Tamil script, as used for initials: எஸ். பி. பாலசுப்ரமணியம், எம்.ஜி.ஆர்.
TAMIL_INITIALS = {
    "ஏ", "பி", "சி", "டி", "ஈ", "எஃப்", "ஜி", "எச்", "ஐ", "ஜே", "கே", "எல்", "எம்", "என்", "ஓ",
    "க்யூ", "ஆர்", "எஸ்", "யூ", "வி", "டபிள்யூ", "எக்ஸ்", "ஒய்", "இசட்",
}


def _is_word_char(c: str) -> bool:
    # Tamil vowel signs are combining marks (not alphabetic), so test the block too.
    return c.isalpha() or "஀" <= c <= "௿"


class SentenceChunker:
    def __init__(self, soft_split_chars: int = 110) -> None:
        self._consumed = 0
        self._last = ""
        self._soft = soft_split_chars

    def push(self, text: str) -> list[str]:
        """Feed the latest cumulative text; get sentences completed since last call."""
        self._last = text
        n = len(text)
        if self._consumed > n:
            self._consumed = n
            return []
        out: list[str] = []
        start = i = self._consumed
        while i < n:
            c = text[i]
            boundary = False
            if c == "\n":
                boundary = True
            elif (
                c in TERMINATORS
                and i + 1 < n                      # something follows -> sentence ended
                and self._follows_boundary(text, i)
                and not self._is_abbrev_or_decimal(text, i)
            ):
                boundary = True
            elif (
                c in ",;:" and i + 1 < n and text[i + 1] == " "
                and i - start >= self._soft
            ):
                boundary = True                    # soft split of an over-long clause
            if boundary:
                s = text[start : i + 1].strip()
                if s:
                    out.append(s)
                self._consumed = start = i + 1
            i += 1
        return out

    def flush(self) -> str | None:
        """Call once the stream ends: the trailing sentence/partial, if any."""
        tail = self._last[self._consumed :].strip()
        self._consumed = len(self._last)
        return tail or None

    @staticmethod
    def _follows_boundary(t: str, i: int) -> bool:
        j = i + 1
        while j < len(t) and t[j] in CLOSERS:
            j += 1
        return j >= len(t) or t[j] in (" ", "\n")

    @staticmethod
    def _is_abbrev_or_decimal(t: str, i: int) -> bool:
        if t[i] != ".":
            return False
        if i > 0 and i + 1 < len(t) and t[i - 1].isdigit() and t[i + 1].isdigit():
            return True                                    # 3.5
        if i >= 2 and t[i - 2] == ".":
            return True                                    # e.g. / U.S.
        j = i - 1
        while j >= 0 and _is_word_char(t[j]):
            j -= 1
        word = t[j + 1 : i]
        if len(word) == 1 and word.isupper():
            return True                                    # initial
        if word in TAMIL_INITIALS:
            return True
        if not word:
            # "1." opening a list item is a marker, not a sentence.
            k = i - 1
            while k >= 0 and t[k].isdigit():
                k -= 1
            if k < i - 1 and (k < 0 or t[k] in " \n"):
                return True
        return word.lower() in TITLES
