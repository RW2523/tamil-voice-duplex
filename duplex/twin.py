"""An English copy of a Tamil document, made by the checking model and indexed beside it.

Why. The answering model misreads literary Tamil sentences that it reads correctly in
English. Measured on the Tamil Ponniyin Selvan (7,702 passages, 256 answers, each question
asked twice; right / declined / wrong):

    the Tamil book alone                         173 / 24 / 59
    with the copy this module makes              189 / 18 / 49      (name list made as in step 2)
    with the trial copy                          193 / 22 / 41      (name list cleaned by hand)
    with a published English part instead        193 / 24 / 39
    with both                                    188 / 19 / 49
    with the copy's name list but not its text   171 / 21 / 64

So the copy helps a Tamil document that has no English beside it about as much as a
published translation does, the gain is the English text and not the names, and it adds
nothing where an English version is already in the index. That is why it is made on
request (a button per Tamil file on the page), not at every upload.

How. Three passes over the Tamil passages, all by the checking model (Qwen3 30B on :8355;
the answering model translated worse: garbled or untranslated passages):

  1. names      each passage: the proper names in it, in Tamil, without case endings.
  2. name list  the names listed in three passages or more (two in a short document),
                without case forms and forms of address of a name that is listed itself.
                Then names are told from ordinary words the first pass also listed
                ("boat", "uncle"): each word is put to the model on its own, and a word it
                writes out in English letters instead of translating is a name; so is one
                the first pass listed in most of the passages that contain it (பழையாறை,
                which the model translates as "Old Arai"). Against a name list cleaned by
                hand this keeps 97 ordinary words too many and drops 12 names of 528
                (asking the model about each word in its sentences was worse: it called
                பூங்குழலி "a type of boat" and dropped 106 names).
  3. translate  each passage, with one fixed English spelling given for every listed name
                in it. Without that neither model keeps a name the same from passage to
                passage (வந்தியத்தேவன் came out as "Vaaniyadevan" and "Vindhyadri"). The
                spelling is made by rule (`spell`), so it is the same everywhere.

The English passages are stored as documents of the same file ("book.pdf · Part 1 … (English)"),
passage for passage, with the same place and page, and each gets the names it uses as its
name list ({English spelling: Tamil}), so Tamil answers write them as the book does.

Cost. About 0.75 s a passage with eight requests at a time (1.6 hours for the novel), during
which the checking model's other users are slower; two at a time while a caller is talking.
The index doubles and answers start about 0.3 s later. The translation has mistakes of its
own (a sorceress became a widow, an owl a crow): it is a reading aid for the answering
model, and the Tamil passages stay in the index beside it.

The work is kept in `rag_store/english_copy/<file>/` as it goes, so a copy that was
interrupted (a restart, the checking model away) goes on from where it stopped.
"""
from __future__ import annotations

import asyncio
import collections
import difflib
import hashlib
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Awaitable, Callable

import httpx

from .book import PART_SEP
from .glossary import sound
from .rag import Chunk

log = logging.getLogger("duplex.twin")

MARK = " (English)"                 # ends the name of a part's copy
WHOLE = "English copy"              # names the copy of a file that is one document
PARALLEL = 8                        # requests at a time (the checking model answers 8 as fast as 1)
PARALLEL_BUSY = 2                   # while a caller is talking
TA = re.compile(r"[஀-௿]")
TA_RUN = re.compile(r"[஀-௿]+(?:[ \-][஀-௿]+)*")
_T = "[஀-௿]"


def is_copy(doc: str) -> bool:
    return doc.endswith(MARK) or doc.endswith(PART_SEP + WHOLE)


def file_of(doc: str) -> str:
    return doc.split(PART_SEP)[0]


# ----------------------------------------------------------------------------- spelling
# Tamil name -> one fixed, readable English spelling, by rule, so always the same.
_V = {"அ": "a", "ஆ": "a", "இ": "i", "ஈ": "i", "உ": "u", "ஊ": "u", "எ": "e", "ஏ": "e", "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au"}
_S = {"ா": "a", "ி": "i", "ீ": "i", "ு": "u", "ூ": "u", "ெ": "e", "ே": "e", "ை": "ai", "ொ": "o", "ோ": "o", "ௌ": "au"}
_C = {"க": "k", "ங": "n", "ச": "s", "ஞ": "n", "ட": "t", "ண": "n", "த": "th", "ந": "n", "ப": "p", "ம": "m", "ய": "y", "ர": "r",
      "ல": "l", "வ": "v", "ழ": "zh", "ள": "l", "ற": "r", "ன": "n", "ஜ": "j", "ஷ": "sh", "ஸ": "s", "ஹ": "h"}
_SOFT = {"க": "g", "ச": "s", "ட": "d", "த": "th", "ப": "b"}             # a single stop between vowels
_NASAL = {"க": "g", "ச": "j", "ட": "d", "த": "d", "ப": "b", "ற": "dr"}   # after its nasal: ng, nj, nd, nd, mb, ndr
_DOUBLED = {"க": ("k", "k"), "ச": ("c", "h"), "ட": ("t", "t"), "த": ("", "th"), "ப": ("p", "p"), "ற": ("t", "r")}
_PULLI = "்"


def spell_word(w: str) -> str:
    units: list[tuple[str, str | None]] = []       # (consonant or "", vowel; None = no vowel)
    i = 0
    while i < len(w):
        ch = w[i]
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if ch in _V:
            units.append(("", _V[ch]))
            i += 1
        elif ch in _C:
            if nxt == _PULLI:
                units.append((ch, None))
                i += 2
            elif nxt in _S:
                units.append((ch, _S[nxt]))
                i += 2
            else:
                units.append((ch, "a"))
                i += 1
        else:
            i += 1
    out: list[str] = []
    for k, (c, v) in enumerate(units):
        if not c:
            out.append(v or "")
            continue
        prev = units[k - 1] if k else None
        after_pulli = prev is not None and prev[1] is None
        if c in _SOFT or c == "ற":
            if after_pulli and prev[0] == c:            # second of a doubled stop: kk, ch, tt, th, pp, tr
                out[-1], s = _DOUBLED[c]
            elif after_pulli and prev[0] in "ஙஞணநமன" and c in _NASAL:
                s = _NASAL[c]
            elif c == "ற":
                s = "r"
            elif v is None or prev is None or after_pulli:
                s = _C[c]
            else:
                s = _SOFT[c]
        else:
            s = _C[c]
        out.append(s + (v or ""))
    r = "".join(out)
    return r[:1].upper() + r[1:]


# Names with a settled English form, and the ordinary words that stand inside names.
KNOWN = {"சோழ": "Chola", "பாண்டிய": "Pandya", "பல்லவ": "Pallava", "இலங்கை": "Lanka", "ஈழ": "Eelam", "சிவபெருமான": "Lord Shiva",
         "சிவன": "Shiva", "திருமால": "Vishnu", "இராமர": "Rama", "ராமர": "Rama", "அயோத்தி": "Ayodhya", "மதுரை": "Madurai",
         "தஞ்சாவூர": "Thanjavur", "காஞ்சி": "Kanchi", "காவேரி": "Kaveri", "காவிரி": "Kaveri", "பொன்னி": "Ponni", "இமயமலை": "Himalaya",
         "கங்கை": "Ganga", "பிரம்மா": "Brahma", "இந்திரன": "Indra", "யமன": "Yama", "துர்க்கை": "Durga"}
WORDS = {"ஏரி": "Lake", "கோயில்": "Temple", "ஆலயம்": "Temple", "நதி": "River", "ஆறு": "River", "மகாராஜா": "Maharaja",
         "சக்கரவர்த்தி": "Emperor", "ராஜ்யம்": "Kingdom", "சாம்ராஜ்யம்": "Empire", "நாடு": "Country", "பெரிய": "Elder",
         "சின்ன": "Younger", "இளைய": "Younger", "கோட்டை": "Fort", "நகர்": "City", "நகரம்": "City", "மலை": "Hill", "தீவு": "Island",
         "இளவரசர்": "Prince", "இளவரசி": "Princess", "ராணி": "Queen", "மன்னர்": "King", "அரசர்": "King", "தாய்": "Mother",
         "குலம்": "Clan", "வம்சம்": "Dynasty", "துறைமுகம்": "Port", "கடல்": "Sea", "மாளிகை": "Palace", "அரண்மனை": "Palace",
         "மடம்": "Monastery", "மன்னர்கள்": "Kings", "மன்னன்": "King", "சோதிடர்": "Astrologer", "ஜோதிடர்": "Astrologer",
         "ஜோசியர்": "Astrologer", "பேரரசு": "Empire", "இளையராணி": "Young Queen", "இளையபிராட்டி": "Young Princess",
         "தளபதி": "Commander", "தனாதிகாரி": "Treasurer", "மண்டலம்": "Region", "கரை": "Bank", "படை": "Army", "கோவில்": "Temple",
         "சிம்மாசனம்": "Throne", "இராஜ்யம்": "Kingdom", "சக்கரவர்த்திகள்": "Emperors", "சிறிய": "Younger", "பழைய": "Old",
         "இளஞ்": "Young", "மண்டபம்": "Hall", "குடிசை": "Hut", "படகோட்டி": "Boatman", "மந்திரவாதி": "Sorcerer", "புத்த": "Buddhist",
         "பிக்ஷு": "Monk", "பிக்ஷுக்கள்": "Monks", "விஹாரம்": "Vihara", "விஹாரங்கள்": "Viharas", "புத்தர்": "Buddha",
         "தமிழ்": "Tamil", "அரபு": "Arab", "அராபியர்": "Arabs", "சீன": "Chinese", "குல": "Clan", "தேவி": "Devi", "தேவர்": "Devar"}


def _known(w: str) -> str:
    for k, v in KNOWN.items():
        if w.rstrip(_PULLI) == k or (w.startswith(k) and len(w) - len(k) <= 2):
            return v
    return ""


def _of_known(w: str) -> bool:
    """A word built on one of the settled names (சோழர்கள், காவேரித்தாய்): a name whatever its ending."""
    return any(w.rstrip(_PULLI) == k or w.startswith(k) for k in KNOWN)


def words(name: str) -> list[str]:
    """A name's words, without the consonant doubled onto a word before the next one
    (கோடிக்கரைக் குழகர்)."""
    ws = [w for w in re.split(r"[\s\-]+", name.strip()) if w]
    return [re.sub(r"(க்|ச்|த்|ப்)$", "", w) if i < len(ws) - 1 and len(w) > 3 else w for i, w in enumerate(ws)]


def spell(name: str) -> str:
    """The English spelling used for a Tamil name everywhere in a copy."""
    return " ".join(WORDS.get(w) or _known(w) or spell_word(w) for w in words(name))


def _stem(w: str) -> str:
    """What stays of a name's word under any case ending or in address: வந்தியத்தேவன் -> வந்தியத்தேவ."""
    m = re.fullmatch(r"(.+?)(ன்|ர்|ள்|ம்)", w)
    return m.group(1) if m and len(m.group(1)) >= 2 else w.rstrip(_PULLI)


def pattern(name: str) -> re.Pattern:
    """Finds a name in running text under any ending; the words of one name stand together."""
    return re.compile("(?<!" + _T + ")" + (_T + r"*\s+").join(re.escape(_stem(w)) for w in words(name)))


# ----------------------------------------------------------------------------- the model
NAMES_SYS = ("From the Tamil passage, list the proper names: specific people, places, rivers, kingdoms, dynasties and temples. "
             "Write each in Tamil exactly as a name, without case endings (கந்தமாறனுடைய -> கந்தமாறன், பழையாறைக்கு -> பழையாறை), one per line. "
             "Do not list ordinary words or bare titles (இளவரசர், சக்கரவர்த்தி, சேநாதிபதி, அரசர், ராணி). If there are none, reply with a single dash.")
WORD_SYS = ("Write the given Tamil word in English. If it is an ordinary word, translate it. If it is the name of a person, place, river, "
            "clan or god, write the name in English letters. Reply with the English only, one to three words.")
TR_SYS = ("You translate passages of a Tamil historical novel into plain modern English, sentence by sentence. "
          "Translate every sentence faithfully; do not summarise, explain, or add anything. "
          "Spell each listed name exactly as given in the list. Reply with the English translation only.")
TR_SYS_PLAIN = TR_SYS.replace("passages of a Tamil historical novel", "passages of a Tamil document")
HEAD_SYS = ("Translate this heading of a Tamil document into English. Spell each listed name exactly as given. "
            "Reply with the English heading only.")


class Model:
    """The checking model, asked one thing at a time; `gate` holds requests back while callers talk."""

    def __init__(self, http: httpx.AsyncClient, url: str, model: str, extra: dict) -> None:
        self.http, self.url, self.model, self.extra = http, url.rstrip("/"), model, extra
        self.failures = 0

    async def ask(self, system: str, user: str, max_tokens: int) -> str:
        last: Exception | None = None
        for attempt in range(4):
            try:
                r = await self.http.post(f"{self.url}/chat/completions", timeout=300, json={
                    "model": self.model, "max_tokens": max_tokens, "temperature": 0.0, **self.extra,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
                r.raise_for_status()
                self.failures = 0
                return (r.json()["choices"][0]["message"]["content"] or "").strip()
            except Exception as exc:                # down, restarting or overloaded: wait and try again
                last = exc
                self.failures += 1
                if self.failures >= 24:
                    break
                await asyncio.sleep(5 * (attempt + 1))
        raise RuntimeError(f"the checking model is not answering ({type(last).__name__})")


Progress = Callable[[str, int, int], None]


async def _spread(items: list, work: Callable[[object], Awaitable[None]], busy: Callable[[], bool],
                  tick: Callable[[], None]) -> None:
    """Runs `work` over the items, PARALLEL at a time, PARALLEL_BUSY while a caller is talking."""
    queue = collections.deque(items)
    stop: list[Exception] = []

    async def worker(i: int) -> None:
        while queue and not stop:
            if i >= (PARALLEL_BUSY if busy() else PARALLEL):
                await asyncio.sleep(3)
                continue
            item = queue.popleft()
            try:
                await work(item)
            except RuntimeError as exc:             # the model is gone: stop everyone, keep what is done
                stop.append(exc)
                return
            tick()

    await asyncio.gather(*(worker(i) for i in range(PARALLEL)))
    if stop:
        raise stop[0]


def _jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                out[row["id"]] = row
            except (ValueError, KeyError, TypeError):
                continue
    return out


def _clean_name(line: str, text: str, got: list[str]) -> str:
    n = re.sub(r"\s+", " ", re.sub(r"^[\s\-•*\d.)]+", "", line).strip(" .,:;")).strip()
    if not n or len(n) < 3 or len(n) > 40 or n in got or re.search(r"[A-Za-z]", n) or not TA.search(n):
        return ""
    return n if all(w.rstrip(_PULLI) in text for w in n.split()) else ""      # every word of it stands in the passage


def name_list(listed: dict[str, list[str]], texts: dict[str, str], bare: dict[str, str]) -> list[str]:
    """The names to hold to one spelling, most often listed first (step 2 of the module notes).
    `bare` is what the model wrote for each word on its own."""
    count: collections.Counter = collections.Counter()
    for names in listed.values():
        for n in {" ".join(words(n)) for n in names}:
            count[n] += 1
    least = 3 if len(texts) >= 300 else 2

    def variant(n: str) -> bool:        # a case form or a form of address of a name that is listed itself
        return n + _PULLI in count or (n.endswith("ா") and any(n[:-1] + e in count for e in ("ன்", "ர்", "ள்", "")))

    cand = [n for n, k in count.items() if k >= least and not variant(n) and not re.search(r"\d", n) and len(n.split()) <= 3]

    def respelt(w: str) -> bool:        # written out in English letters, not translated: a name
        return difflib.SequenceMatcher(None, sound(bare.get(w, "").replace(" ", "")), sound(spell_word(w))).ratio() >= 0.6

    def is_name(w: str) -> bool:
        return w not in WORDS and (_of_known(w) or respelt(w))

    keep = []
    for n in cand:
        ws = n.split()
        if any(is_name(w) for w in ws):
            keep.append(n)
        elif count[n] >= 8 and not all(w in WORDS for w in ws):
            p = pattern(n)                          # listed as a name in most passages that contain it
            if count[n] >= 0.6 * sum(1 for t in texts.values() if p.search(t)):
                keep.append(n)
    return sorted(keep, key=lambda n: -count[n])


def candidate_words(listed: dict[str, list[str]], passages: int) -> list[str]:
    """The words step 2 puts to the model on their own."""
    count: collections.Counter = collections.Counter()
    for names in listed.values():
        for n in {" ".join(words(n)) for n in names}:
            count[n] += 1
    least = 3 if passages >= 300 else 2
    return sorted({w for n, k in count.items() if k >= least and len(n.split()) <= 3 for w in n.split()
                   if w not in WORDS and not _of_known(w)})


def usable(en: str, source: str) -> bool:
    """A translation that came back whole: in English, and neither cut short nor run on."""
    if not en or len(TA.findall(en)) > 0.2 * len(en):
        return False
    return 0.35 * len(source) <= len(en) <= 4 * len(source)


async def make(source: list[Chunk], work: Path, model: Model, progress: Progress,
               busy: Callable[[], bool] = lambda: False) -> tuple[list[Chunk], dict[str, dict]]:
    """The English copy of the Tamil passages `source` (one file's): (its passages, and for each
    document of the copy {"copy_of": the Tamil document, "names": {English spelling: Tamil}}).
    Work files in `work` let a second call go on where the first stopped."""
    work.mkdir(parents=True, exist_ok=True)
    texts = {c.id: c.text for c in source}
    novel = len(source) >= 300

    # 1. the names each passage lists
    names_file, done = work / "names.jsonl", 0
    listed = {k: v["names"] for k, v in _jsonl(names_file).items() if k in texts}
    todo = [c for c in source if c.id not in listed]
    progress("listing names", len(listed), len(source))
    with open(names_file, "a", encoding="utf-8") as f:
        async def list_names(c: Chunk) -> None:
            got: list[str] = []
            for line in (await model.ask(NAMES_SYS, c.text, 150)).splitlines():
                n = _clean_name(line, c.text, got)
                if n:
                    got.append(n)
            listed[c.id] = got[:16]
            f.write(json.dumps({"id": c.id, "names": got[:16]}, ensure_ascii=False) + "\n")
            f.flush()
        await _spread(todo, list_names, busy, lambda: progress("listing names", len(listed), len(source)))

    # 2. the name list
    progress("sorting names", 0, 0)
    words_file = work / "words.json"
    bare: dict[str, str] = json.loads(words_file.read_text(encoding="utf-8")) if words_file.exists() else {}

    async def judge(w: str) -> None:
        reply = await model.ask(WORD_SYS, w, 12)
        bare[w] = (reply.splitlines() or [""])[0].strip(' ."')
    await _spread([w for w in candidate_words(listed, len(source)) if w not in bare], judge, busy, lambda: None)
    words_file.write_text(json.dumps(bare, ensure_ascii=False, indent=0), encoding="utf-8")
    lexicon = await asyncio.to_thread(name_list, listed, texts, bare)
    (work / "lexicon.json").write_text(json.dumps(lexicon, ensure_ascii=False), encoding="utf-8")
    found = {n: pattern(n) for n in lexicon}
    first = {n: _stem(words(n)[0]) for n in lexicon}        # a plain look for it before the pattern: ten times faster
    english = {n: spell(n) for n in lexicon}

    def present(text: str, most: int = 20) -> list[str]:
        return [n for n in lexicon if first[n] in text and found[n].search(text)][:most]

    def with_names(names: list[str], rest: str) -> str:
        head = "Names (spell them exactly like this):\n" + "\n".join(f"{n} = {english[n]}" for n in names) + "\n\n" if names else ""
        return head + rest

    # 3. the passages, in English. A change to the name list (a second run after more passages
    #    were listed) makes the passages it touches be translated again.
    twin_file = work / "twin.jsonl"
    names_of: dict[str, list[str]] = await asyncio.to_thread(lambda: {k: present(t) for k, t in texts.items()})
    twin = {k: v for k, v in _jsonl(twin_file).items() if k in texts and v.get("names") == names_of[k]}
    todo = [c for c in source if c.id not in twin]
    progress("translating", len(twin), len(source))
    system = TR_SYS if novel else TR_SYS_PLAIN
    with open(twin_file, "a", encoding="utf-8") as f:
        async def translate(c: Chunk) -> None:
            names = names_of[c.id]
            en = await model.ask(system, with_names(names, "Passage:\n" + c.text), 1000)
            row = {"id": c.id, "names": names, "en": re.sub(r"^(Translation|English|Passage)\s*:\s*", "", en).strip()}
            twin[c.id] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        await _spread(todo, translate, busy, lambda: progress("translating", len(twin), len(source)))

    # headings: each piece between the separators once ("Part · Chapter 3 - title")
    progress("translating headings", 0, 0)
    pieces = list(dict.fromkeys(p for c in source for p in c.heading.split(PART_SEP) if TA.search(p)))
    pieces += [p for p in dict.fromkeys(part for c in source for part in c.doc.split(PART_SEP)[1:]) if p not in pieces and TA.search(p)]
    heads_file = work / "heads.json"
    heads: dict[str, str] = json.loads(heads_file.read_text(encoding="utf-8")) if heads_file.exists() else {}

    async def head(piece: str) -> None:
        reply = await model.ask(HEAD_SYS, with_names(present(piece, 5), "Heading: " + piece), 40)
        heads[piece] = re.sub(r"^(Heading|Title|English)\s*:\s*", "", (reply.splitlines() or [piece])[0]).strip(' "“”')
    await _spread([p for p in pieces if p not in heads], head, busy, lambda: None)
    heads_file.write_text(json.dumps(heads, ensure_ascii=False, indent=0), encoding="utf-8")

    def in_english(text: str) -> str:
        out = PART_SEP.join(heads.get(p) or p for p in text.split(PART_SEP))
        return TA_RUN.sub(lambda m: spell(m.group(0)), out)

    # the copy: passage for passage, in documents named after the ones they copy
    chunks: list[Chunk] = []
    docs: dict[str, dict] = {}
    ids: dict[str, str] = {}
    left_out = 0
    for c in source:
        row = twin.get(c.id)
        en = (row or {}).get("en", "").strip()
        if not usable(en, c.text):
            left_out += 1
            continue
        en = TA_RUN.sub(lambda m: spell(m.group(0)), en).replace(" -- ", " — ")      # " -- " marks a list entry
        file, _, part = c.doc.partition(PART_SEP)
        doc = f"{file}{PART_SEP}{in_english(part)}{MARK}" if part else f"{file}{PART_SEP}{WHOLE}"
        entry = docs.setdefault(doc, {"copy_of": c.doc, "names": {}})
        ids.setdefault(doc, uuid.uuid4().hex[:10])
        for n in row["names"]:
            if re.search(r"\b" + re.escape(english[n]) + r"\b", en) if n in english else False:
                entry["names"][english[n]] = n
        chunks.append(Chunk("t" + hashlib.md5((doc + c.id).encode()).hexdigest()[:11], ids[doc], doc, "en",
                            in_english(c.heading), en, c.seq, c.page))
    log.info("English copy: %d of %d passages (%d left out), %d names held to one spelling, documents %s",
             len(chunks), len(source), left_out, len(lexicon), sorted(docs))
    return chunks, docs
