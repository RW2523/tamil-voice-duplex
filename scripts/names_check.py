"""Names in an answer: near-misses are given the document's spelling, ordinary words are left alone.

Needs no models and no server:   .venv/bin/python scripts/names_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duplex.glossary import name_alone, named_by, naming_words, only_names, respell_english, respell_tamil   # noqa: E402

NAMES = ["முருகய்யன்", "ராக்கம்மாள்", "ஆதித்த கரிகாலன்", "கண்டராதித்தர்", "செம்பியன் மாதேவி", "பூங்குழலி",
         "ஆழ்வார்க்கடியான் நம்பி", "குடந்தை", "பட்டர்", "பிரம்ம", "அமுதன்", "மந்தாகினி", "கொடும்பாளூர்", "பழுவூர்",
         "அநிருத்தப் பிரம்ம", "குந்தவை", "வீரபாண்டியன்"]
REPAIRED = [   # as the model wrote it, as it must be spoken
    ("முருகைய்யன் ராக்கம்மலின் கணவன்.", "முருகய்யன் ராக்கம்மாளின் கணவன்."),
    ("முருகுய்யன்.", "முருகய்யன்."),
    ("அவர் ராகக்கமாலின் கணவன்.", "அவர் ராக்கம்மாளின் கணவன்."),
    ("அதியன் காரிகாலனின் நண்பர்.", "அதியன் கரிகாலனின் நண்பர்."),
    ("குந்தவை காரிக்காலனைச் சந்திக்க அனுப்பினாள்.", "குந்தவை கரிகாலனைச் சந்திக்க அனுப்பினாள்."),
    ("அவர் கன்டாதித்தர் மற்றும் செம்பியன் மாதேவி ஆகியோரின் மகன்.", "அவர் கண்டராதித்தர் மற்றும் செம்பியன் மாதேவி ஆகியோரின் மகன்."),
    ("காண்டராதித்தரின் இளைய சகோதரர்.", "கண்டராதித்தரின் இளைய சகோதரர்."),
    ("பூங்கூழலியின் தந்தை.", "பூங்குழலியின் தந்தை."),
    ("அழ்வார்க்கடியான் நம்பி.", "ஆழ்வார்க்கடியான் நம்பி."),
    ("மாண்டகினி அவளுடைய சகோதரி.", "மந்தாகினி அவளுடைய சகோதரி."),
    ("கோடும்பலூர் இளவரசரின் மகள்.", "கொடும்பாளூர் இளவரசரின் மகள்."),
    ("நந்தினி, பழுலுவூர் பிரபுவின் மனைவி.", "நந்தினி, பழுவூர் பிரபுவின் மனைவி."),
    ("மன்னர் அனிருத்த பிரம்ம ராயர்.", "மன்னர் அநிருத்த பிரம்ம ராயர்."),
    ("வீரா-பாண்டியனின் முன்னாள் பணியாளர்.", "வீரபாண்டியனின் முன்னாள் பணியாளர்."),
]
UNTOUCHED = [  # ordinary words that sit close to a name, and forms of a name that are already right
    "அவர் குழந்தையைக் காப்பாற்றினார்.", "அவர் ஒரு தீவிரமான பக்தர்.", "சுந்தர சோழரின் பிரதம மந்திரி.",
    "சோழப் பேரரசின் முதன்மை அமைச்சர்.", "அது அமுதம் போன்றது.", "கரிகாலர் காஞ்சியில் இருந்தார்.",
    "கரிகாலனிடம் ஒரு கடிதம் கொடுத்தான்.", "குந்தவையின் தந்தை சுந்தர சோழர்.", "குந்தவைக்கு ஒரு தோழி உண்டு.",
    "முருகய்யனின் மனைவி ராக்கம்மாள் ஆவார்.", "மன்னிக்கவும், அந்தத் தகவல் என்னிடம் உள்ள ஆவணங்களில் இல்லை.",
]
# English answers: the document's names, and the words of the passages the answer was written from.
EN_NAMES = {"Poonkuzlali": "பூங்குழலி", "Murugaiyyan": "முருகய்யன்", "Indra": "இந்திரன்", "Friday": "வெள்ளி", "Sundara Chozla": "சுந்தர சோழர்"}
EN_SHOWN = frozenset("translated by indira neelameggham poonkuzlali murugaiyyan's sister".split())
EN_REPAIRED = [
    ("Poonkuzhali is Murugaiyyan's sister.", "Poonkuzlali is Murugaiyyan's sister."),
    ("Murugaiyan is a boatman.", "Murugaiyyan is a boatman."),
]
EN_UNTOUCHED = ["It was translated by Indira Neelameggham.", "Sundara Chozla was the emperor.", "The emperor regarded her keenly.",
                "Sorry, that information is not in my documents."]
# An answer written around a second reading that is just a name: (sentence, as it must be spoken).
ALONE_Q, ALONE_SAID, ALONE_KNOWN = "முருகய்யனின் மனைவி யார்?", ["ராக்கம்மாள்"], ["முருகய்யன்", "பூங்குழலி", "கோடிக்கரை"]
ALONE = [
    ("முக்கோணல்வாதி, ராக்கம்மாளின் கணவர் ஆவார்.", "ராக்கம்மாள்."),
    ("முக்கோணல்வாசல் பூங்கொடியின் மனைவி ராக்கம்மாள் ஆவாள்.", "ராக்கம்மாள்."),
    ("பூங்குழலியின் சகோதரியான ராக்கம்மாள், முருகய்யனின் மனைவி ஆவார்.", "ராக்கம்மாள்."),
    ("முருகய்யனின் மனைவி ராக்கம்மாள் ஆவார்.", "முருகய்யனின் மனைவி ராக்கம்மாள் ஆவார்."),
    ("ராக்கம்மாள் தான் முருகய்யனின் மனைவி.", "ராக்கம்மாள் தான் முருகய்யனின் மனைவி."),
    ("ராக்கம்மாள்.", "ராக்கம்மாள்."),
]
ONLY = [("Raakammal", ["ராக்கம்மாள்"]), ("Raakammal (ராக்கம்மாள்)", ["ராக்கம்மாள்"]), ("Raakammal and Poonkuzlali", ["ராக்கம்மாள்", "பூங்குழலி"]),
        ("Raakammal of Kodi Karai", []), ("A boatman's wife", []), ("11 hours", [])]
ONLY_NAMES = {"Raakammal": "ராக்கம்மாள்", "Poonkuzlali": "பூங்குழலி", "Kodi Karai": "கோடிக்கரை"}

# A question, a list entry, and how many of the question's words name that entry (the part
# before " -- "): entries named by the question always reach the reranker.
NAMED = [("Who is Nandini?", "Nandini, Young-Queen of Pazluvoor -- An extraordinarily beautiful woman.", 1),
         ("Who is Nandini?", "Vasuki -- Nandini's maid.", 0),                       # named in the description only
         ("Who is the young queen?", "Nandini, Young-Queen of Pazluvoor -- A beautiful woman.", 0),   # ordinary words
         ("Who was the wife of Sundara Chozla?", "Sundara Chozla Paranthaka -- Emperor of the Chozla Kingdom.", 2),
         ("Who was the wife of Sundara Chozla?", "Arinjaya Chozla -- Sundara Chozla's father.", 1),
         ("Who is Nandini?", "Nandini was abandoned by her mother.", 0),            # not a list entry
         ("கரிகாலனின் தாய் யார்?", "ஆதித்த கரிகாலன் -- பட்டத்து இளவரசர்.", 1),
         ("நந்தினி யார்?", "வாசுகி -- நந்தினியின் பணிப்பெண்.", 0)]


def main() -> None:
    bad = []
    for question, entry, want in NAMED:
        got = named_by(naming_words(question), entry)
        if got != want:
            bad.append(f"  {question!r} names {entry[:40]!r}: expected {want}, got {got}")
    for wrote, want in ALONE:
        got = name_alone(wrote, ALONE_Q, ALONE_SAID, ALONE_KNOWN)
        if got != want:
            bad.append(f"  {wrote!r}\n     expected {want!r}\n     got      {got!r}")
    for reading, want in ONLY:
        got = only_names(reading, ONLY_NAMES)
        if got != want:
            bad.append(f"  names in {reading!r}: expected {want!r}, got {got!r}")
    for wrote, want in EN_REPAIRED:
        got = respell_english(wrote, EN_NAMES, leave=EN_SHOWN)
        if got != want:
            bad.append(f"  {wrote!r}\n     expected {want!r}\n     got      {got!r}")
    for text in EN_UNTOUCHED:
        got = respell_english(text, EN_NAMES, leave=EN_SHOWN)
        if got != text:
            bad.append(f"  {text!r} must stay as it is\n     got      {got!r}")
    for wrote, want in REPAIRED:
        got = respell_tamil(wrote, NAMES)
        if got != want:
            bad.append(f"  {wrote!r}\n     expected {want!r}\n     got      {got!r}")
    for text in UNTOUCHED:
        got = respell_tamil(text, NAMES)
        if got != text:
            bad.append(f"  {text!r} must stay as it is\n     got      {got!r}")
    total = len(REPAIRED) + len(UNTOUCHED) + len(EN_REPAIRED) + len(EN_UNTOUCHED) + len(ALONE) + len(ONLY) + len(NAMED)
    print(f"{total - len(bad)} of {total} name checks passed")
    if bad:
        print("\n".join(bad))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
