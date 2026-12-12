"""Tell the recogniser what to expect: the names in the documents, and that it is
being asked a question.

The Tamil recogniser spells a name it has never seen from the sound alone and gets it
nearly right: "ஹாவிரி" for காவிரி, "அருண்மொழி" for அருள்மொழி, "பந்தியத் தேவல்" for
வந்தியத்தேவன். The names of the uploaded documents are known (the name glossary). A
heard word that is a near miss of one of them is offered as a correction
(`NameRepair`), and the recogniser decides from the audio whether the corrected
sentence is about as likely as the one it wrote (`WhisperASR._settle`). A word that
merely resembles a name ("பெண்ணின்" / பொன்னி, "புத்தகம்" / பௌத்த) is clearly less
likely and stays.

Measured on 288 spoken questions about a book (scripts/asr_names_eval.py --told) and
120 real voices reading news (scripts/bench_asr.py tamil-medium-told):
                                  names heard   news sentences changed   time
    recogniser alone                242/312              -              243 ms
    + corrections (this)            271/312           0 of 120          250 ms
    + leaning towards names
      while it writes, as well      274/312           7 of 120          248 ms
The last row added the score of the letters that continue a known name during
decoding. It won three names and spoilt ordinary words that begin like one
("பிறகு" -> "பிரகலாத்தின்", "பாறையை" -> "பார்த்தையும்"), so it was taken out.
Whisper's own way of doing this, a text prompt, was worse still: 196/312 with 8 names
in the prompt, 110/312 with 23.

The same check settles one more confusion (`question_fix`): "எங்கே" (where) heard as
"இங்கே" (here) turns a question into a statement that nothing can answer.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .followup import EVERYDAY

ENDINGS = ("ன்", "ர்", "ம்", "ள்")       # கரிகாலன் -> கரிகால: case endings attach to the stem
MIN_NAME = 5                             # code points; shorter names are everyday words too
# Letters the recogniser swaps freely; folded before a heard word is compared with a name.
FOLD = str.maketrans({"ண": "ந", "ன": "ந", "ற": "ர", "ள": "ல", "ழ": "ல"})
_WORD = re.compile(r"[஀-௿]+")


def name_forms(names) -> list[tuple[str, str]]:
    """(spelling, what must follow it) for every word of every name: the word itself
    ("கரிகாலன்", anything may follow) and its stem ("கரிகால", which only ever continues
    with the consonant of its own ending: கரிகாலனை, கரிகாலனுக்கு)."""
    forms = {}
    for name in names:
        for part in name.replace("-", " ").split():
            if part in EVERYDAY or len(part) < MIN_NAME:
                continue
            forms[part] = ""
            for e in ENDINGS:
                if part.endswith(e) and len(part) - len(e) >= MIN_NAME and part[: -len(e)] not in EVERYDAY:
                    forms.setdefault(part[: -len(e)], e[0])
    return sorted(forms.items())


@dataclass(frozen=True)
class Fix:
    """One offered correction: `heard` in the transcript replaced by `put`, giving
    `text`. It is taken if the recogniser finds `text` at most `margin` less likely
    (natural log, whole sentence) than what it wrote.

    The margins come from 288 spoken questions about a book and 120 real voices reading
    news (which name nobody in the book, so every correction offered there is wrong):
        corrections that were right        from +1.8 down to -5.7, a few down to -9.0
        wrong ones, names under 12 letters   -6.1 (பெண்ணின் -> பொன்னின்) and below
        wrong ones, longer names           -18 and below
    so 5 for names under 8 letters, 6 up to 11, 10 from 12 (letters = code points). With
    these, and one differing letter allowed in names under 8 letters, two in names under
    12 and three in longer ones, no news sentence was changed."""
    heard: str
    put: str
    text: str
    margin: float


def _nearest_prefix(name: str, word: str) -> tuple[int, int]:
    """(edits, length) of the prefix of `word` that is nearest to `name`."""
    prev = list(range(len(word) + 1))
    for i, x in enumerate(name, 1):
        cur = [i]
        for j, y in enumerate(word, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    best = min(range(len(word) + 1), key=lambda j: (prev[j], abs(j - len(name))))
    return prev[best], best


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


class NameRepair:
    """Offers corrections for words that are near misses of a known name."""

    def __init__(self, names) -> None:
        self.forms = [(form, form.translate(FOLD), follow.translate(FOLD)) for form, follow in name_forms(names)]
        # Stems left out of `forms` for being everyday words too (செல்வ) still mark a word as
        # one to leave alone: "செல்வனை" is செல்வன் with a case ending, not a near miss of it.
        self._stems = tuple({(part[: -len(e)] + e[0]).translate(FOLD) for name in names
                             for part in name.replace("-", " ").split() for e in ENDINGS
                             if part.endswith(e) and len(part) >= MIN_NAME})
        # Comparing a word with every name letter by letter took 240 ms for a long sentence.
        # A name within k edits of a word shares all but 2k of its letter pairs with it, so
        # only the names that share enough pairs are compared (and each word only once).
        self._pairs: dict[str, list[int]] = {}
        self._need = []
        for i, (_, ff, _) in enumerate(self.forms):
            pairs = {ff[j:j + 2] for j in range(len(ff) - 1)}
            self._need.append(max(1, len(pairs) - 2 * self.allowed(len(ff))))
            for pair in pairs:
                self._pairs.setdefault(pair, []).append(i)
        self._seen: dict[tuple[str, bool], tuple | None] = {}

    @staticmethod
    def allowed(n: int) -> int:
        """Letters that may differ in a name of `n` code points."""
        return 1 if n < 8 else 2 if n < 12 else 3

    def _match(self, chunk: str, joined: bool):
        """The name nearest to `chunk` (a heard word, or two or three run together):
        (how sure, the name with the word's own ending, letters that differed, length of the name)."""
        if (chunk, joined) in self._seen:
            return self._seen[chunk, joined]
        if len(self._seen) > 20000:
            self._seen.clear()
        best = self._seen[chunk, joined] = self._compare(chunk, joined)
        return best

    def _compare(self, chunk: str, joined: bool):
        folded = chunk.translate(FOLD)
        shared: dict[int, int] = {}
        for pair in {folded[j:j + 2] for j in range(len(folded) - 1)}:
            for i in self._pairs.get(pair, ()):
                shared[i] = shared.get(i, 0) + 1
        best = None
        for i in sorted(i for i, n in shared.items() if n >= self._need[i]):
            form, ff, follow = self.forms[i]
            d, cut = _nearest_prefix(ff, folded)
            rest = chunk[cut:]
            if d > self.allowed(len(ff)) or len(rest) > (1 if joined else 5):
                continue
            if d == 0 and not follow and not joined:
                return ((0.0,), form + rest, 0, len(form))     # the name itself, whatever is attached to it
            if follow:
                if not rest or rest[0].translate(FOLD) != follow:
                    continue                            # a stem only continues with its own ending
            elif rest and (form.endswith("்") or (_is_mark(rest[0]) and _is_mark(form[-1]))):
                continue                                # nothing attaches to a closed ending
            key = (d / len(ff), len(rest), -len(ff))
            if best is None or key < best[0]:
                best = (key, form + rest, d, len(form) + (2 if follow else 0))
        return best

    def _near_misses(self, text: str) -> list[tuple]:
        """(how sure, start, end, what to put, letters that differ, length of the name), not overlapping."""
        words = [(m.start(), m.end(), m.group(0)) for m in _WORD.finditer(text)]
        found = []
        for i, (a, b, word) in enumerate(words):
            one = self._match(word, False) if len(word) >= MIN_NAME else None
            if one and one[2] == 0:                     # a name already, at most spelt with the other n / l / r
                if one[1] != word:
                    found.append(((-1.0,), a, b, one[1], 0, one[3]))
                continue
            folded = word.translate(FOLD)
            if any(folded.startswith(stem) and len(folded) - len(stem) <= 4 for stem in self._stems):
                continue
            if one:
                found.append((one[0], a, b, one[1], one[2], one[3]))
            for span in (2, 3):                         # a name heard as two or three words
                if i + span > len(words):
                    break
                m = self._match("".join(w for _, _, w in words[i:i + span]), True)
                if m:
                    found.append((m[0], a, words[i + span - 1][1], m[1], max(1, m[2]), m[3]))
        found.sort()
        out, used = [], []
        for item in found:
            if not any(item[1] < ub and ua < item[2] for ua, ub in used):
                used.append((item[1], item[2]))
                out.append(item)
        return out

    def is_name(self, word: str) -> bool:
        """`word` is a known name with nothing attached (in either spelling of n / l / r)."""
        m = self._match(word, False) if len(word) >= MIN_NAME else None
        return bool(m) and m[2] == 0 and len(m[1]) == len(word)

    def spell(self, text: str) -> str:
        """Names that differ from the documents' spelling only in letters the recogniser
        swaps freely (அனிருத்தர் / அநிருத்தர்) written the documents' way."""
        for _, a, b, new, d, _ in sorted(self._near_misses(text), key=lambda x: -x[1]):
            if d == 0:
                text = text[:a] + new + text[b:]
        return text

    def fixes(self, text: str) -> list["Fix"]:
        """A `Fix` for every near miss of a name in `text`, the surest first."""
        out = []
        for _, a, b, new, d, n in self._near_misses(text):
            if d > 0:
                out.append(Fix(text[a:b], new, text[:a] + new + text[b:], 5.0 if n < 8 else 6.0 if n < 12 else 10.0))
        return out


# "here" as heard -> "where". Whether someone said இங்கே or எங்கே cannot be told from
# the audio: over 80 spoken sentences the recogniser found the other word 0.5 to 8.5
# less likely in both directions. What decides is that this is asked of an assistant
# that answers questions: a sentence in which nothing asks anything, and that has
# "here" in it, is read as the question. (Not done for இப்போது / இப்படி: "tell me now"
# and "do it like this" are things people do say to it.)
HERE_TO_WHERE = {"இங்கே": "எங்கே", "இங்கு": "எங்கு", "இங்க": "எங்க"}
WHERE_MARGIN = 8.5
_ASKS = re.compile(r"^(எ|ஏன்|யா)|[ாோ]$")          # a question word, or the -ஆ / -ஓ of a yes/no question


def question_fix(text: str, is_name=None) -> list[Fix]:
    """If nothing in `text` asks anything, the one word that would make it a question:
    "… இங்கே வாழ்கிறாள்" -> "… எங்கே வாழ்கிறாள்", and a name with "யார்" (who) run into
    it, "ஆழ்வார்க்கடியான் நம்பியார்" -> "… நம்பி யார்" (`is_name` says what a name is)."""
    words = _WORD.findall(text)
    if len(words) < 2 or any(_ASKS.search(w) for w in words):
        return []
    for m in _WORD.finditer(text):
        word = m.group(0)
        new = HERE_TO_WHERE.get(word)
        if new is None and is_name and word.endswith("யார்") and is_name(word[:-4]):
            new = word[:-4] + " யார்"
        if new:
            return [Fix(word, new, text[:m.start()] + new + text[m.end():], WHERE_MARGIN)]
    return []


class Hints:
    """What the documents tell the recogniser: built from the Tamil spellings of their
    names, rebuilt when the name list changes."""

    def __init__(self, names) -> None:
        self.repair = NameRepair(sorted(set(names)))

    def spell(self, text: str) -> str:
        return self.repair.spell(text)

    def fixes(self, text: str) -> list[Fix]:
        return self.repair.fixes(text) + question_fix(text, self.repair.is_name)
