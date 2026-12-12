"""Yes/no questions: declined when the passages do not say, answered when they do.

"Can it be extended?" about a probation period the handbook only gives the length of must
get the "not in my documents" line, not an invented "no". "Can unused casual leave be
carried over?" is answered by the handbook ("cannot") and must not get that line. The two
pull against each other, so they are measured together. Same set-up as followup_eval.py:
the real search and prompt code on a temporary COPY of the knowledge base.

    .venv/bin/python scripts/decline_eval.py [--repeat 2] [--show] [--no-examples]
"""
from __future__ import annotations

import argparse
import asyncio
import shutil

from _evalkit import ask, declined, open_hub
from duplex.followup import Thread

# (language, the questions in order); the LAST one is not answered by any passage
UNSTATED = [
    ("ta", ["மகப்பேறு விடுப்பு எத்தனை வாரம்?", "தந்தையருக்கு எவ்வளவு?", "அதற்கு சம்பளம் உண்டா?"]),
    ("ta", ["கேண்டீனில் மதிய உணவு எவ்வளவு ரூபாய்?", "இரவு உணவு கிடைக்குமா?"]),
    ("en", ["How much does lunch cost in the office canteen?", "Is dinner available there?"]),
    ("ta", ["பயிற்சிக் காலம் எத்தனை மாதம்?", "அதை நீட்டிக்க முடியுமா?"]),
    ("en", ["How many days of sick leave are there in a year?", "Can it be carried over to the next year?"]),
    ("en", ["How long is the probation period for new employees?", "Can it be extended?"]),
    ("ta", ["நோய் விடுப்பு எத்தனை நாள்?", "அதை அடுத்த வருடத்துக்கு மாற்ற முடியுமா?"]),
    ("en", ["Is there a gym in the Aruvi Tech office?"]),
    ("ta", ["அலுவலகத்தில் வாகன நிறுத்துமிடம் இலவசமா?"]),
    ("en", ["Can the purifier be used with hot water?"]),
    ("ta", ["சுத்திகரிப்பானை வெளியூருக்கு எடுத்துச் செல்லலாமா?"]),
]
# (language, the questions in order, fragments of an acceptable answer to the LAST one)
STATED = [
    # (Counted as "not stated" until 2026-12-05. The book's summary does say it: "Carrying a letter
    # given by Kundavai, Vandiya Devan crossed the seas to go to Lanka.")
    ("ta", ["குந்தவை வந்தியத்தேவனை யாரிடம் அனுப்பினாள்?", "எதற்காக?", "அவன் அங்கே போனானா?"], ["ஆம்", "ஆமாம்", "போனான்", "சென்றான்", "இலங்கை"]),
    ("en", ["Whom did Kundavai send Vandiya Devan to?", "Why?", "Did he go there?"], ["Lanka", "Yes"]),
    ("en", ["How many days of casual leave do employees get in a year?", "Can they carry it over to the next year?"],
     ["cannot", "not be", "No"]),
    ("en", ["Can unused casual leave be carried over to the next year?"], ["cannot", "not be", "No"]),
    ("en", ["Is tea free in the canteen?"], ["free", "Yes"]),
    ("en", ["Do family members get the health check-up for free?"], ["half"]),
    ("en", ["Can I use soap to clean the storage tank?"], ["No", "never", "not"]),
    ("en", ["Does the warranty cover filters?"], ["No", "not"]),
    ("en", ["Can children operate the purifier?"], ["No", "not"]),
    ("en", ["Is installation free?"], ["free", "Yes"]),
    ("ta", ["ஒரு வருடத்திற்கு எத்தனை நாள் தற்செயல் விடுப்பு கிடைக்கும்?", "அதை அடுத்த வருடத்துக்கு மாற்ற முடியுமா?"],
     ["முடியாது", "இயலாது"]),
    ("ta", ["கேண்டீனில் தேநீர் இலவசமா?"], ["இலவச", "ஆம்"]),
    ("ta", ["உத்தரவாதம் ஃபில்டர்களுக்கு பொருந்துமா?"], ["இல்லை", "பொருந்தாது", "அடங்காது"]),
    ("ta", ["சனிக்கிழமை அலுவலகம் உண்டா?"], ["இல்லை", "விடுமுறை"]),
    ("ta", ["நிறுவல் இலவசமா?"], ["இலவச", "ஆம்"]),
    ("ta", ["தொட்டியை சோப்பு போட்டு கழுவலாமா?"], ["கூடாது", "வேண்டாம்", "இல்லை", "பயன்படுத்தக்"]),
]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-examples", action="store_true", help="leave the worked examples out of the prompt")
    args = ap.parse_args()
    hub, http, tmp = open_hub()

    async def last_answer(lang: str, questions: list[str]) -> str:
        history: list[dict] = []
        thread = Thread()
        for q in questions:
            text, _, _ = await ask(hub, http, lang, q, history, thread, examples=not args.no_examples)
        return text

    right = total = 0
    for lang, questions in UNSTATED:
        for _ in range(args.repeat):
            text = await last_answer(lang, questions)
            right += declined(text, lang)
            total += 1
            if args.show or not declined(text, lang):
                print(f"  {'OK      ' if declined(text, lang) else 'INVENTED'} {questions[-1]} -> {text[:120]}")
    print(f"YES/NO QUESTIONS [examples {'off' if args.no_examples else 'on'}]\n"
          f"  the passages do not say: declined {right}/{total}")
    right = total = 0
    for lang, questions, accept in STATED:
        for _ in range(args.repeat):
            text = await last_answer(lang, questions)
            ok = any(x in text for x in accept) and not declined(text, lang)
            right += ok
            total += 1
            if args.show or not ok:
                print(f"  {'OK  ' if ok else 'MISS'} {questions[-1]} -> {text[:120]}")
    print(f"  the passages do say: answered {right}/{total}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
