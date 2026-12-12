"""Repair of English text extracted from PDFs whose font lost its ligatures.

Some PDFs (Project Madurai's English e-texts, for one) draw "tt", "tti", "tf", "ti"
and "ft" as single ligature glyphs with no proper text mapping. Extraction then
yields "ma7er" (matter), "geTng" (getting), "respecZul" (respectful), "mee ng"
(meeting) and "a er" (after). Search copes with some of that; a voice reading the
answer aloud does not.

Every change is checked against an English word list, so ordinary text is left
alone: a fragment is only joined when the result is a real word and at least one
of the pieces is not. Names that are not in the word list are fixed only by the
unambiguous in-word patterns (PaTnam -> Pattinam).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

WORDLIST = Path("/usr/share/dict/words")
UNICODE_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st"}
IN_WORD = [(re.compile(r"(?<=[a-z])7(?=[a-z])"), "tt"),        # ma7er   -> matter
           (re.compile(r"(?<=[a-z])T(?=[a-z])"), "tti"),       # geTng   -> getting
           (re.compile(r"(?<=[a-z])Z(?=[a-z])"), "tf"),        # frighZul -> frightful
           (re.compile(r'(?<=[a-z])"(?=[a-z])'), "ti")]        # transla"on -> translation
DROPPED = ("ti", "ft", "tti", "tf", "tt")                       # glyphs that came out as a space
WORD = re.compile(r"[A-Za-z]+")
# Word tails the damage leaves behind. Some happen to be in word lists ("en", "er"),
# so they are named here instead of being looked up.
TAILS = {"ng", "ll", "ons", "on", "en", "er", "ce", "ced", "ve", "ly", "le", "nued", "nue", "c", "cs", "es", "ed"}
# Before these words, a bare "me" is the tail of "time" ("long me", "this me"), never the pronoun.
BEFORE_TIME = {"the", "this", "that", "some", "long", "first", "last", "any", "every", "each", "same", "right",
               "one", "what", "which", "short", "little", "more", "much", "another", "second", "third", "next",
               "good", "hard", "his", "her", "their", "my", "our", "your", "enough", "such", "many", "several",
               "few", "whole", "entire"}


@lru_cache(maxsize=1)
def english_words() -> tuple[frozenset[str], frozenset[str]]:
    """(common words, proper nouns), both lower-cased. Kept apart because the word
    list is full of names ("Tina", "Tim", "Tito") that must not be manufactured out
    of fragments, while "Egyp ans" still has to become "Egyptians"."""
    if not WORDLIST.exists():
        return frozenset(), frozenset()
    common, proper = set(), set()
    for w in WORDLIST.read_text(errors="ignore").splitlines():
        w = w.strip()
        if w.isalpha():
            (common if w.islower() else proper).add(w.lower())
    return frozenset(common), frozenset(proper - common)


SHORT = {"a", "i", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it", "me", "my",
         "no", "of", "on", "or", "so", "to", "up", "us", "we", "oh", "am"}


def _is_word(w: str, words, proper_ok: bool = False) -> bool:
    """A real English word (inflected forms included). One- and two-letter strings
    only count if they are everyday words, since word lists carry every letter."""
    common, proper = words
    low = w.lower()
    if len(low) <= 2:
        return low in SHORT
    if low in common or (proper_ok and w[:1].isupper() and low in proper):
        return True
    for suffix in ("s", "es", "ed", "ing", "ly", "d"):
        if low.endswith(suffix) and len(low) > len(suffix) + 2 and low[: -len(suffix)] in common:
            return True
    return False


def _is_fragment(w: str, words) -> bool:
    return w.lower() in TAILS or not _is_word(w, words, proper_ok=True)


def _joined(a: str, b: str, words) -> str | None:
    """`a` and `b` as one word with a dropped ligature restored, if that is a word."""
    for lig in DROPPED:
        if _is_word(a + lig + b, words, proper_ok=True):
            return a + lig + b
    return None


def looks_damaged(text: str) -> bool:
    """The signature of a ligature-less PDF: digits and capitals stranded inside
    lowercase words, or many orphaned word tails."""
    n = max(1, len(text.split()))
    stranded = len(re.findall(r"[a-z][7TZ][a-z]", text))
    tails = len(re.findall(r"\b[a-z]+ (?:ng|ons|on|ll|ve|ce|ced|nued)\b", text))
    return stranded >= 5 or (tails >= 10 and tails / n > 0.002)


def repair(text: str, log: list | None = None, force: bool = False) -> tuple[str, int]:
    """Returns (repaired text, number of words changed). Unicode ligature characters
    are always normalised; the rest only runs on text that `looks_damaged` (or with
    `force`, for a passage of a document already known to be damaged).
    `log`, if given, collects (before, after) for every join."""
    fixed = 0
    for lig, plain in UNICODE_LIGATURES.items():
        if lig in text:
            fixed += text.count(lig)
            text = text.replace(lig, plain)
    if not (force or looks_damaged(text)):
        return text, fixed
    for pat, rep in IN_WORD:
        text, n = pat.subn(rep, text)
        fixed += n
    words = english_words()
    if not words[0]:
        return text, fixed

    spans = [m.span() for m in WORD.finditer(text)]

    def follows(k: int) -> str | None:
        """Word k+1, if it comes after exactly one space and starts in lower case."""
        if k + 1 < len(spans) and spans[k + 1][0] == spans[k][1] + 1 and text[spans[k][1]] == " ":
            nxt = text[spans[k + 1][0]:spans[k + 1][1]]
            return nxt if nxt[0].islower() else None
        return None

    out: list[str] = []
    pos, i = 0, 0
    while i < len(spans):
        a0, a1 = spans[i]
        a = text[a0:a1]
        out.append(text[pos:a0])
        pos = a1
        merged, used = None, 1
        b = follows(i)
        a_frag = _is_fragment(a, words)
        if b is not None:
            b_frag = _is_fragment(b, words)
            c = follows(i + 1)
            # "He s ll": `s` belongs with `ll` (still), not with `He`. Leave it for the next step.
            b_goes_right = c is not None and not a_frag and _joined(b, c, words) is not None
            if (a_frag or b_frag) and not b_goes_right:
                merged = _joined(a, b, words)                          # "mee ng" -> "meeting"
                used = 2
                if merged is None and c is not None:                    # "ins ga on" -> "instigation"
                    for l1 in DROPPED[:2]:
                        for l2 in DROPPED[:2]:
                            if merged is None and _is_word(a + l1 + b + l2 + c, words, proper_ok=True):
                                merged, used = a + l1 + b + l2 + c, 3
                if merged is None and b_frag and not a_frag:
                    if b == "ll":                                       # "wait ll" -> "wait till"
                        merged = f"{a} till"
                    elif len(b) >= 2 and b.lower() not in TAILS:        # "some ny" -> "some tiny"
                        for lig in DROPPED[:2]:
                            if merged is None and _is_word(lig + b, words):
                                merged = f"{a} {lig}{b}"
            elif not a_frag and b == "me" and a.lower() in BEFORE_TIME:  # "long me" -> "long time"
                merged, used = f"{a} time", 2
        if merged is None and a_frag and len(a) >= 2 and (a.lower() == "le" or a.lower() not in TAILS):
            for lig in DROPPED[:2]:                                     # "le" -> "left", "swi" -> "swift"
                if merged is None and _is_word(a + lig, words):
                    merged, used = a + lig, 1
        if merged is None:
            out.append(a)
            i += 1
            continue
        end = spans[i + used - 1][1]
        if log is not None:
            log.append((text[a0:end], merged))
        fixed += 1
        out.append(merged)
        pos = end
        i += used
    out.append(text[pos:])
    return "".join(out), fixed
