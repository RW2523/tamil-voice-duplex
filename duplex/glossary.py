"""Per-document name glossary: how the names in an English document are spelt in Tamil.

Asked in Tamil about an English text, the answering model has to write the names in
Tamil script, and it guesses differently every time (Poonkuzlali came out as
"பூங்கொத்தன்", "பூர்விக பௌர்ணமி", …). With the Tamil spelling written in brackets
right after each name in the passage — "Karikala (கரிகாலன்)" — it copies it. Measured
on eight Tamil questions over an English novel, three samples each:
    passages as they are      15/24 right, 13/24 names spelt correctly
    glossary line in prompt   22/24, 22/24
    names substituted         20/24, 17/24
    names annotated in line   24/24, 24/24      <- what `annotate` does

The glossary is filled automatically when a document is uploaded and can be edited
afterwards. The automatic spelling asks the translator model (Agaram) to translate a
whole sentence containing the name and takes whatever differs from the same sentence
with a dummy name; bare-name prompts were right for under half the names, this for
94% when the work's title is recognised and about two thirds when it is not. So the
automatic entries are a first draft, and edits are what make them right.
"""
from __future__ import annotations

import json
import re
import threading
from collections import Counter
from pathlib import Path

from .ligatures import english_words

TOKEN = re.compile(r"[A-Z][a-z]+(?:-[A-Za-z]+)*")
TAMIL_WORD = re.compile(r"[஀-௿]+(?:-[஀-௿]+)*")
MAX_NAMES = 400
# Words of the carrier sentence that the translator sometimes moves next to the name.
FRAME_WORDS = {"என்ற", "என்பது", "என்னும்", "எனும்", "என்பவர்", "பெயராக", "பெயர்", "பெயராகும்", "உள்ளது", "ஒரு", "ஓர்",
               "முக்கியமான", "முக்கிய", "ஆகும்", "கதாபாத்திரம்", "இடம்பெற்றுள்ளது", "புத்தகத்தில்", "நூலில்", "நாவலில்"}


def extract_names(text: str) -> list[tuple[str, int]]:
    """Proper names in an English text, most frequent first: capitalised words that
    are not ordinary English words and never appear in lower case, plus the frequent
    two- and three-word runs of them ("Vandiya Devan", "Sundara Chozla")."""
    common, _ = english_words()
    lower = set(re.findall(r"\b[a-z][a-z-]+\b", text))
    counts = Counter(TOKEN.findall(text))
    single = {w for w, n in counts.items()
              if n >= 2 and len(w) >= 3 and w.lower() not in common and w.lower() not in lower}
    runs: Counter = Counter()
    for m in re.finditer(r"[A-Z][a-z]+(?:-[A-Za-z]+)*(?: [A-Z][a-z]+(?:-[A-Za-z]+)*){1,2}", text):
        words = m.group(0).split()
        for size in (3, 2):
            for i in range(len(words) - size + 1):
                part = words[i:i + size]
                if all(w in single for w in part):
                    runs[" ".join(part)] += 1
    names = [(r, n) for r, n in runs.items() if n >= 3] + [(w, counts[w]) for w in single]
    names.sort(key=lambda x: (-x[1], x[0]))
    return names[:MAX_NAMES]


def annotate(text: str, names: dict[str, str]) -> str:
    """"Karikala" -> "Karikala (கரிகாலன்)" for every glossary name in the text,
    longest names first so "Vandiya Devan" wins over "Devan"."""
    keys = [k for k in sorted(names, key=len, reverse=True) if names[k]]
    if not keys:
        return text
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")((?:'s|’s)?)\b")
    return pattern.sub(lambda m: f"{m.group(1)}{m.group(2)} ({names[m.group(1)]})", text)


def name_from_translations(with_name: str, baselines: list[str]) -> str:
    """The Tamil words of a translated carrier sentence that are not in the same
    sentence translated with a dummy name: that difference is the name."""
    words = TAMIL_WORD.findall(with_name)
    for base in baselines:
        pool = TAMIL_WORD.findall(base)
        kept = []
        for w in words:
            if w in pool:
                pool.remove(w)
            else:
                kept.append(w)
        kept = [w for w in kept if w not in FRAME_WORDS]    # "… என்ற X பெயராக உள்ளது"
        if 0 < len(kept) <= 4:
            return " ".join(kept)
    return ""


def plausible(english: str, tamil: str) -> bool:
    """Rejects obvious extraction accidents (empty, a whole clause, a fragment)."""
    if not tamil or not re.fullmatch(r"[஀-௿ \-]+", tamil):
        return False
    letters_en = sum(c.isalpha() for c in english)
    letters_ta = sum("஀" <= c <= "௿" for c in tamil)
    return 0.45 * letters_en <= letters_ta <= 2.6 * letters_en


class NameGlossary:
    """{document name: {"title": str, "status": "building"|"ready", "names": {english: tamil}}},
    kept as one JSON file beside the index. The entry of a machine-made English copy
    (twin.py) also has "copy_of": the Tamil document it was made from."""

    def __init__(self, root: Path) -> None:
        self.path = Path(root) / "glossary.json"
        self._lock = threading.RLock()
        from .rag import read_json
        self.docs: dict[str, dict] = read_json(self.path, {})

    def _save(self) -> None:
        from .rag import write_atomic
        write_atomic(self.path, json.dumps(self.docs, ensure_ascii=False, indent=1))

    def entry(self, doc: str) -> dict:
        return self.docs.get(doc) or {"title": "", "status": "none", "names": {}}

    def names(self, doc: str) -> dict[str, str]:
        return self.entry(doc)["names"]

    def copies_of(self, doc: str) -> list[str]:
        """The English copies made from the Tamil document `doc`."""
        with self._lock:
            return [name for name, e in self.docs.items() if e.get("copy_of") == doc]

    def put(self, doc: str, *, title: str | None = None, status: str | None = None,
            names: dict[str, str] | None = None, merge: bool = False, copy_of: str | None = None) -> None:
        with self._lock:
            e = self.docs.setdefault(doc, {"title": "", "status": "none", "names": {}})
            if copy_of is not None:
                e["copy_of"] = copy_of
            if title is not None:
                e["title"] = title[:120]
            if status is not None:
                e["status"] = status
            if names is not None:
                clean = {k[:80]: v.strip()[:80] for k, v in names.items() if k.strip()}
                e["names"] = {**e["names"], **clean} if merge else clean
            self._save()

    def remove(self, doc: str) -> None:
        with self._lock:
            if self.docs.pop(doc, None) is not None:
                self._save()


# ----------------------------------------------------------------------------- names in a question
# A Tamil question about an English document is translated before the search, and the
# translator spells names its own way: "ரவிதாசன் யார்?" came back as "Who is Ravitasan?" where
# the book writes "Ravidasa", and the reranker gave the passage that defines him 0.001
# (0.9 and more once the name is the book's). The glossary knows both spellings, so a name
# the Tamil question contains is put into the translation the way the document writes it.
_FOLD_TA = str.maketrans({"ண": "ந", "ன": "ந", "ற": "ர", "ள": "ல", "ழ": "ல"})
_TA_ENDINGS = ("ன்", "ர்", "ம்", "ள்")
_WORD = re.compile(r"[A-Za-z][A-Za-z-]*")
_SOUNDS = (("zh", "l"), ("zl", "l"), ("th", "t"), ("dh", "t"), ("sh", "s"), ("ch", "c"), ("aa", "a"), ("ee", "i"),
           ("oo", "u"), ("ai", "ei"), ("w", "v"), ("d", "t"), ("g", "k"), ("b", "p"), ("z", "l"))


def sound(name: str) -> str:
    """A name reduced to roughly how it sounds, so that two transliterations of one Tamil
    name compare equal or nearly: Poonkuzlali / Poonkuzhali, Vandiya Devan / Vanthiyathevan."""
    s = re.sub(r"[^a-z]", "", name.lower())
    for a, b in _SOUNDS:
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", s)


def _alike(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio()


def names_asked(question: str, names: dict[str, str]) -> list[str]:
    """The glossary names (English spelling) a Tamil question contains, longest first."""
    words = [w.translate(_FOLD_TA) for w in TAMIL_WORD.findall(question)]
    found = []
    for en, ta in names.items():
        parts = [next((p[: -len(e)] for e in _TA_ENDINGS if p.endswith(e)), p).translate(_FOLD_TA) for p in ta.split()]
        if parts and all(len(p) >= 3 and any(w.startswith(p) for w in words) for p in parts):
            found.append(en)
    return sorted(found, key=lambda n: (-len(n.split()), -len(n)))


def document_spelling(english: str, wanted: list[str], floor: float = 0.75) -> str:
    """`english` with each name of `wanted` written as given, replacing the run of words that
    sounds most like it ("Who is Ravitasan?" + Ravidasa -> "Who is Ravidasa?"). A name that
    is already there, or that nothing in the sentence resembles, changes nothing."""
    placed: list[str] = []                                   # sound of every word already settled
    for name in wanted:
        if re.search(rf"\b{re.escape(name)}\b", english, re.I):
            placed += [sound(w) for w in name.split()]
            continue
        target = sound(name)
        if len(target) < 3 or any(target == p or target in p for p in placed if len(p) > len(target)):
            continue                                         # "Devan" after "Vandiya Devan" went in
        tokens = list(_WORD.finditer(english))
        best = (floor, None)
        for size in range(1, len(name.split()) + 2):
            for i in range(len(tokens) - size + 1):
                run = tokens[i:i + size]
                heard = sound("".join(t.group(0) for t in run))
                if any(sound(t.group(0)) in placed for t in run):
                    continue
                score = _alike(heard, target)
                if score > best[0] or (score == best[0] and best[1] and size < len(best[1])):
                    best = (score, run)
        if best[1] is None:
            # Nothing sounds like it: the Tamil name is not a spelling of the document's at all
            # ("பழுவேட்டரையர்" for the book's "Lord Pazluvoor"). If the translation holds exactly
            # one word that is neither English nor a name already settled, that word is it.
            common, _ = english_words()
            odd = [t for t in tokens[1:] if t.group(0)[0].isupper() and t.group(0).lower() not in common
                   and sound(t.group(0)) not in placed and len(t.group(0)) >= 5]
            if len(odd) == 1:
                best = (floor, odd)
        if best[1]:
            a, b = best[1][0].start(), best[1][-1].end()
            english = english[:a] + name + english[b:]
        placed += [sound(w) for w in name.split()]
    return english


def _name_tail(part: str, names) -> str:
    """The name that ends a description with no full stop before the next entry: the longest
    run of up to four closing words made of the document's names ("... merely one year
    Arulmozli Varma" -> "Arulmozli Varma"; "... Doctors' Son Poonkuzlali" -> "Poonkuzlali").
    Without a name list, the last word if it is capitalised."""
    words = part.split()
    if len(words) < 2 or not words[-1][0].isupper():
        return ""
    if not names:
        return words[-1]
    known = {w.strip(",.;").lower() for n in names for w in n.split()}
    is_name = lambda w: w.strip(",.;").lower() in known      # noqa: E731
    if not is_name(words[-1]):
        return words[-1]
    take = 1
    for size in range(2, min(4, len(words) - 1) + 1):
        run = words[-size:]
        if is_name(run[0]) and all(is_name(w) or w in ("of", "the") for w in run):
            take = size
    return " ".join(words[-take:])


def entries_of(text: str, names=None, mark: str = " -- ") -> list[str]:
    """The entries of a passage that is a list ("Name -- who that is. Name -- who that is. ...");
    [text] for any other passage. An entry's name is what follows the last full stop before the
    mark; where a description has no full stop ("Pinakapani -- Pazlayarai Doctors' Son
    Poonkuzlali -- Daughter of ..."), the name that ends it (`_name_tail`; `names`: the
    document's name list)."""
    if text.count(mark) < 3:
        return [text]
    parts = text.split(mark)
    lines, cur = [], parts[0].strip()
    for i, part in enumerate(parts[1:]):
        cut = max(part.rfind(". "), part.rfind("? "), part.rfind("! "))
        head = part[cut + 2:].strip() if cut != -1 else ""
        if cut == -1:
            head = _name_tail(part.rstrip(), names)
            cut = len(part.rstrip()) - len(head) - 1 if head else -1
        if i < len(parts) - 2 and head and head[0].isupper() and len(head.split()) <= 10:
            lines.append(f"{cur}{mark}{part[:cut + 1].strip()}")
            cur = head
        else:
            cur = f"{cur}{mark}{part.strip()}"
    lines.append(cur)
    return lines


_NAME_TOKEN = re.compile(r"[A-Za-z]+|[\u0b80-\u0bff]+")


def _name_tokens(text: str) -> list[str]:
    """Words of a name or a question in a form that can be compared: English lower-cased,
    Tamil with look-alike letters folded and a final pulli dropped (கரிகாலன் / கரிகாலனின்)."""
    return [w.lower() if w.isascii() else w.translate(_FOLD_TA).rstrip("்") for w in _NAME_TOKEN.findall(text)]


def naming_words(question: str) -> frozenset[str]:
    """The words of a question that can be the name of a list entry: in English, words of
    four letters or more that are not ordinary English ("Who is Nandini?" -> nandini); in
    Tamil, every word of three letters or more."""
    common, _ = english_words()
    return frozenset(w for w in _name_tokens(question)
                     if ((len(w) >= 4 and w not in common) if w.isascii() else len(w) >= 3))


def named_by(words: frozenset[str], entry: str, mark: str = " -- ") -> int:
    """How many of a question's `naming_words` are in the name of a list entry (what comes
    before the mark). Tamil question words carry endings, so there a name word need only
    begin one."""
    if not words or mark not in entry:
        return 0
    head = set(_name_tokens(entry.split(mark, 1)[0]))
    return sum(1 for w in words if w in head or (not w.isascii() and any(len(t) >= 3 and w.startswith(t) for t in head)))


def respell_english(question: str, names: dict[str, str], floor: float = 0.9, leave: frozenset = frozenset()) -> str:
    """An English question with near-miss spellings of the document's names put right
    ("Poonkuzhali" -> "Poonkuzlali"). Only words that are not ordinary English and that
    sound almost exactly like a name are touched. `leave`: lower-case words to keep as they
    are (for an answer: every word of the passages it was written from)."""
    common, _ = english_words()
    known = {}
    for en in names:
        for part in [en] + en.split():
            if len(sound(part)) >= 5:
                known.setdefault(sound(part), part)
    exact = {w.lower() for en in names for w in en.split()}

    def fix(m: re.Match) -> str:
        w = m.group(0)
        if w.lower() in exact or w.lower() in common or w.lower() in leave or len(w) < 5:
            return w
        s = sound(w)
        if s in known:
            return known[s]
        near = max(known, key=lambda k: _alike(s, k), default=None)
        return known[near] if near and _alike(s, near) >= floor else w
    return _WORD.sub(fix, question) if names else question


# ----------------------------------------------------------------------------- names in a Tamil answer
# Even with the Tamil spelling written beside every name in the passages, the answering model
# now and then writes a name its own way: "முருகைய்யன்" and "முருகுய்யன்" for முருகய்யன்,
# "ராக்கம்மல்" for ராக்கம்மாள், "கன்டாதித்தர்" for கண்டராதித்தர். About one Tamil answer in twelve
# over an English document had such a word (20 of 237 recorded answers), and the voice then
# says a name nobody in the book has. So before a sentence is checked and spoken, a word that
# is a near-miss of a name in the passages it was written from is given that name's spelling,
# with whatever case ending it carried.
_TA_VOWEL = {"அ": "a", "ஆ": "a", "இ": "i", "ஈ": "i", "உ": "u", "ஊ": "u", "எ": "e", "ஏ": "e", "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au"}
_TA_SIGN = {"ா": "a", "ி": "i", "ீ": "i", "ு": "u", "ூ": "u", "ெ": "e", "ே": "e", "ை": "ai", "ொ": "o", "ோ": "o", "ௌ": "au"}
_TA_CONS = {"க": "k", "ங": "n", "ச": "s", "ஞ": "n", "ட": "t", "ண": "n", "த": "t", "ந": "n", "ப": "p", "ம": "m", "ய": "y",
            "ர": "r", "ல": "l", "வ": "v", "ழ": "l", "ள": "l", "ற": "r", "ன": "n", "ஜ": "j", "ஷ": "s", "ஸ": "s", "ஹ": "h"}
_PULLI = "்"
# Endings a name takes: after a final consonant (முருகய்யன் + இன் = முருகய்யனின்) ...
_AFTER_CONSONANT = ("்", "ின்", "ை", "ுக்கு", "ும்", "ால்", "ிடம்", "ுடன்", "ோடு", "ில்", "ுடைய", "ின", "ாக", "ான", "ே", "ா",
                    "ிடமிருந்து", "ிலிருந்து", "ையும்", "ுக்கும்", "ினால்", "ிடமும்", "ைப்", "ைக்", "ைச்", "ைத்",
                    "ுக்குப்", "ுக்குக்", "ுக்குச்", "ுக்குத்", "ைப்பற்றி", "ைவிட")
# ... and after a final vowel, behind a glide (குந்தவை + இன் = குந்தவையின்) or doubled (குந்தவைக்கு).
_AFTER_VOWEL = ("", "க்கு", "க்கும்", "க்குப்", "க்குக்", "க்குச்", "க்குத்", "ப்", "க்", "ச்", "த்")
_BEHIND_GLIDE = ("ின்", "ை", "ும்", "ால்", "ிடம்", "ுடன்", "ோடு", "ில்", "ுடைய", "ின", "ாக", "ான", "ே", "ா", "ிடமிருந்து",
                 "ிலிருந்து", "ையும்", "ினால்", "ிடமும்", "ைப்", "ைக்", "ைச்", "ைத்", "ைப்பற்றி", "ைவிட")


def sound_ta(word: str) -> str:
    """A Tamil word reduced to roughly how it sounds: long and short vowels alike, the three
    n's, two r's and three l's alike, doubled letters single."""
    out = []
    for i, ch in enumerate(word):
        if ch in _TA_CONS:
            out.append(_TA_CONS[ch])
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if nxt != _PULLI and nxt not in _TA_SIGN:
                out.append("a")
        elif ch in _TA_SIGN:
            out.append(_TA_SIGN[ch])
        elif ch in _TA_VOWEL:
            out.append(_TA_VOWEL[ch])
    return re.sub(r"(.)\1+", r"\1", "".join(out))


def _letters(word: str) -> int:
    return sum(ch in _TA_CONS or ch in _TA_VOWEL for ch in word)


def _endings(word: str, vowel_final: bool) -> list[tuple[str, str]]:
    """(stem, ending) for every ending `word` could be carrying, the bare word last. For a name
    that ends in a consonant the stem is given with that consonant closed (முருகைய்யனின் ->
    முருகைய்யன் + ின்); for one that ends in a vowel the glide goes with the ending."""
    out = []
    if vowel_final:
        tails = [t for t in _AFTER_VOWEL if t] + [g + t for g in "யவ" for t in _BEHIND_GLIDE]
        for t in sorted(tails, key=len, reverse=True):
            if word.endswith(t) and len(word) > len(t):
                out.append((word[: -len(t)], t))
        return out + [(word, "")]
    for t in sorted(_AFTER_CONSONANT, key=len, reverse=True):
        if t != _PULLI and word.endswith(t) and len(word) > len(t) and word[-len(t) - 1] in _TA_CONS:
            out.append((word[: -len(t)] + _PULLI, t))
    return out + [(word, _PULLI if word.endswith(_PULLI) else "")]


def _skeleton(sound: str) -> str:
    return re.sub(r"[aeiou]", "", sound)


def _one_letter_apart(a: str, b: str) -> bool:
    """One of them is the other with a single letter left out."""
    if abs(len(a) - len(b)) != 1:
        return False
    long, short = (a, b) if len(a) > len(b) else (b, a)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _same_name(heard: str, name: str) -> float:
    """How surely a word that sounds like `heard` is the name that sounds like `name` (0 = it
    is not). Ordinary words sit close to short names (குழந்தை "child" beside குடந்தை, பக்தர்
    "devotee" beside பட்டர், பிரதம "prime" beside பிரம்ம), so a short name is matched only by
    the same sound, the same consonants with other vowels, or, from four consonants up, one
    consonant dropped or added. A long name may differ a little anywhere."""
    if heard == name:
        return 1.0
    score = _alike(heard, name)
    a, b = _skeleton(heard), _skeleton(name)
    if len(b) >= 4 and (a == b or (_one_letter_apart(a, b) and score >= 0.85)):
        return max(score, 0.9)
    return score if len(name) >= 10 and score >= 0.85 else 0.0


def respell_tamil(text: str, names: list[str]) -> str:
    """`text` with near-misses of `names` (Tamil spellings) written as given, each keeping the
    ending it had. Only words of four letters or more that are not already a form of one of
    the names are looked at (see `_same_name` for what counts as a near-miss)."""
    # ("அநிருத்தப் பிரம்ம" is listed with the joining ப்; the name is அநிருத்த.)
    parts = sorted({re.sub(r"[பகசத]்$", "", p) for n in names for p in n.split() if _letters(p) >= 4})
    parts = [p for p in parts if _letters(p) >= 4]
    if not parts:
        return text
    known = [(p, p[:-1] if p.endswith(_PULLI) else p, sound_ta(p)) for p in parts]

    def fix(m: re.Match) -> str:
        w = m.group(0)
        if _letters(w) < 4:
            return w
        # Already a form of a name: the name itself, with an ending, or its respectful or
        # adjectival form (கரிகாலன் -> கரிகாலனின், கரிகாலர், கரிகால).
        if any(w.startswith(body[:-1]) for _, body, _ in known):
            return w
        heard = sound_ta(w)
        best = (0.0, "")
        for p, body, s in known:
            if _alike(heard[: len(s) + 1], s) < 0.7:
                continue
            closed = p.endswith(_PULLI)
            for stem, ending in _endings(w, not closed):
                score = _same_name(sound_ta(stem), s)
                if score > best[0]:
                    if closed:
                        form = body + ending if ending else p
                    else:
                        glide = "ய" if p[-1] in "ிீைெே" else "வ"
                        form = p + (glide + ending[1:] if ending[:1] in ("ய", "வ") else ending)
                    best = (score, form)
        return best[1] or w
    return TAMIL_WORD.sub(fix, text)


# ----------------------------------------------------------------------------- an answer that is a name
# An answer written around a second reading (duplex/check.py) that is nothing but a name should
# be that name with the question's words: "முருகய்யனின் மனைவி ராக்கம்மாள்." Now and then the
# answering model writes something else next to it, even sampling cold: "முக்கோணல்வாதி,
# ராக்கம்மாளின் கணவர் ஆவார்" (a word that is nobody's name, where முருகய்யன் was meant; too far
# from it for `respell_tamil`), or a detail the passages do not give ("பூங்குழலியின் சகோதரியான
# ராக்கம்மாள்"). There is no Tamil dictionary here to tell a real word from a mangled one, so
# the test is what the sentence is made of: the question's words, names, and plain joining
# words. Anything else, and the name alone is spoken, which is the answer.
_JOINING = {"ஆவார்", "ஆவாள்", "ஆவான்", "ஆவர்", "ஆகும்", "ஆகியோர்", "தான்", "என்பவர்", "என்பவள்", "என்பவன்", "என்பது", "என்று",
            "அவர்", "அவள்", "அவன்", "அவரது", "அவளது", "அவனது", "அவருடைய", "அவளுடைய", "அது", "இது", "இவர்", "இவள்",
            "மற்றும்", "பெயர்", "ஆவணங்களின்படி", "பகுதியின்படி"}
_BETWEEN_NAMES = re.compile(r"\s*(?:,|/|&|\band\b)\s*")


def only_names(reading: str, names: dict[str, str]) -> list[str]:
    """The Tamil spellings of the names in `reading` if it consists of one to three glossary
    names and nothing else ("Raakammal", "Kundavai and Nandini"); otherwise []."""
    text = re.sub(r"\([^)]*\)", " ", reading).strip(" .")
    found = []
    for part in _BETWEEN_NAMES.split(text):
        part = part.strip()
        if not names.get(part):
            return []
        found.append(names[part])
    return found if 1 <= len(found) <= 3 else []


def name_alone(sentence: str, question: str, said: list[str], known: list[str]) -> str:
    """`sentence` was written around the names `said` (Tamil). Returned as it is when every
    word of it is one of the question's, a form of a name (`said` or `known`) or a joining
    word; otherwise the names alone."""
    if not said:
        return sentence
    asked = TAMIL_WORD.findall(question)
    bodies = [re.sub(r"[பகசத]?்$", "", p) for n in list(said) + list(known) for p in n.split()]
    bodies = [b[:-1] for b in bodies if len(b) >= 4]

    def fine(w: str) -> bool:
        if _letters(w) < 3 or w in _JOINING or any(w.startswith(b) for b in bodies):
            return True
        for a in asked:
            same = next((i for i, (x, y) in enumerate(zip(w, a)) if x != y), min(len(w), len(a)))
            if same >= max(3, min(len(w), len(a)) - 1):
                return True
        return False
    if all(fine(w) for w in TAMIL_WORD.findall(sentence)):
        return sentence
    return " மற்றும் ".join(said) + "."
