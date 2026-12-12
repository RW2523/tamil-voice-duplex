"""Single questions in all four directions: Tamil or English question, Tamil or English file.

Same set-up as followup_eval.py: the real search and prompt code on a temporary COPY of
the knowledge base. An English answer in Tamil written with English letters counts as
wrong. The Tamil questions are the ones in data/rag_eval/questions.json.

    .venv/bin/python scripts/answers_eval.py [--repeat 2] [--show] [--only ta|en] [--no-examples]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil

from _evalkit import ROMANISED, ROOT, ask, declined, open_hub
from duplex.followup import Thread

# (question, fragments of an acceptable answer; None = must decline)
OVER_TAMIL = [
    ("What are the office hours?", ["9:30", "nine thirty", "6:30"]),
    ("Which days are holidays for the office?", ["Saturday", "Sunday"]),
    ("When is the lunch break?", ["one", "1"]),
    ("How many days of casual leave do employees get in a year?", ["12", "twelve"]),
    ("Can unused casual leave be carried over to the next year?", ["cannot", "can not", "not be", "No"]),
    ("How early must an employee inform the manager before taking leave?", ["one day", "a day", "1 day"]),
    ("How many days of sick leave are there in a year?", ["10", "ten"]),
    ("When does an employee have to submit a medical certificate?", ["three", "3"]),
    ("How long is maternity leave?", ["26", "twenty-six", "twenty six"]),
    ("How many days of paternity leave do fathers get?", ["10", "ten"]),
    ("On which days can employees work from home?", ["Wednesday"]),
    ("How long is the probation period for new employees?", ["6", "six"]),
    ("When is the monthly salary credited?", ["last working day"]),
    ("How is the payslip sent?", ["email", "e-mail"]),
    ("How much is the monthly travel allowance?", ["2,400", "2400", "two thousand four hundred"]),
    ("How much does lunch cost in the office canteen?", ["45", "forty-five", "forty five"]),
    ("Is tea free in the canteen?", ["free", "Yes"]),
    ("How many days of notice must an employee give to resign?", ["60", "sixty"]),
    ("When must the company laptop be returned?", ["three", "3"]),
    ("In which months is the performance review held?", ["April", "October"]),
    ("How much is the referral bonus?", ["25,000", "25000", "twenty-five thousand", "twenty five thousand"]),
    ("In which month is the annual health check-up held?", ["January"]),
    ("Do family members get the health check-up for free?", ["half"]),
    ("Does the Aruvi Tech office work on Saturdays?", ["No", "holiday", "not", "Monday to Friday", "Monday through Friday"]),
    ("Who is the chief executive of Aruvi Tech?", None),
    ("What is the dress code at Aruvi Tech?", None),
    ("How many days of earned leave do employees get?", None),
]
OVER_ENGLISH = [
    ("How long is the warranty on the water purifier?", ["18", "eighteen"]),
    ("What does a blinking red light mean on the purifier?", ["filter"]),
    ("How often must the RO membrane be replaced?", ["2 years", "two years"]),
    ("Can I use soap to clean the storage tank?", ["No", "never", "not"]),
    ("Does the warranty cover filters?", ["No", "not"]),
    ("How much does the annual maintenance contract cost?", ["2,999", "2999"]),
    ("Where is the purifier manufactured?", ["Coimbatore"]),
    ("What should I do if water leaks from the bottom?", ["inlet valve", "customer care"]),
    ("How many ships were sent to arrest Prince Arulmozli?", ["two", "Two", "2"]),
    ("What is the purifier's noise level in decibels?", None),
]


# Tamil questions as speech recognition leaves them (the first eight are what Whisper made
# of a synthetic voice; the rest are misspelt by hand in the same way). None = must decline.
GARBLED = [
    ("வேலையை விட்டு விளக எத்தனை நாள் முனரிவிப்பு கொடுக்க வேண்டும்?", ["60", "அறுபது"]),
    ("சிவோப்பு வளக்கு மின்னு நாள் என்ன அர்த்தம்?", ["ஃபில்டர்", "வடிகட்டி", "பில்டர்"]),
    ("ஒரு வருடத்திற்கு எத்தனை நாள் தர்ச்சையில் விடுப்பு கிடைக்கும்", ["12", "பன்னிரண்டு"]),
    ("மகப் பேரு விடுப்பு எத்தனை வாரம்?", ["26", "இருபத்து"]),
    ("செயல்திரன் மதிப்பீடு எந்த மாதங்களில் நடக்கும்?", ["ஏப்ரல்"]),
    ("தண்ணீர் சுத்திகரிப்பானுக்கு உத்தரவாத எத்தனை மாதம்?", ["18", "பதினெட்டு"]),
    ("இந்த ஏந்திரம் ஒரு மணி நேரத்தில் எத்தனை லிட்டர் தண்ணீரை சுத்த", ["15", "பதினைந்து"]),
    ("இந்த தண்ணீர் சுத்திகரிப்பான் எந்த ஊரில் தயாரிக்கப்படிகிறது?", ["கோய"]),
    ("பயிர்ச்சி காலம் எத்தனை மாதம்?", ["6", "ஆறு"]),
    ("கேன்டீனில் மதிய உனவு எவ்வளவு ரூபாய்?", ["45", "நாற்பத்"]),
    ("பரிந்துறை போனஸ் எவ்வளவு?", ["25"]),
    ("வீட்டிலிருந்து வேளை செய்ய எந்த நாட்கலில் அனுமதி?", ["புதன்"]),
    ("பில்டரை எத்தனை மாதத்துக்கு ஒரு முரை மாத்த வேண்டும்?", ["6", "ஆறு"]),
    ("வாடிக்கையாலர் சேவை மய்யம் எத்தனை மணி வரை இயங்கும்?", ["8", "எட்டு"]),
    ("இளவரசர் அருள்மொளியை கைது செய்ய எத்தனை கப்பல்கல் அனுப்பப்பட்டன?", ["இரண்டு", "2"]),
    ("நோய் விடுப்பு எடுக்க மருத்துவ சான்றிதல் எப்போது வேண்டும்?", ["மூன்று", "3"]),
    ("சென்னையில் நாளை மழை பெய்யுமா?", None),
    ("நிறுவனத்தின் தலமை அதிகாரி யார்?", None),
    ("அலுவலகத்தில் உடை கட்டுப்பாடு என்ன?", None),
]


# The same eight questions about the novel pm1013.pdf (Ponniyin Selvan, in English), asked
# in Tamil and in English. Skipped when that file is not in the knowledge base.
BOOK = "pm1013.pdf"
BOOK_TA = [
    ("குந்தவை வந்தியத்தேவனை யாரிடம் அனுப்பினாள்?", ["கரிகால"]),
    ("கடலில் காய்ச்சலுடன் இருந்த இளவரசரைக் காப்பாற்றியது யார்?", ["பூங்குழலி"]),
    ("இளவரசர் அருள்மொழியை கைது செய்ய எத்தனை கப்பல்கள் அனுப்பப்பட்டன?", ["இரண்டு", "2"]),
    ("இளவரசரை பூங்குழலி எங்கே கொண்டு சென்றாள்?", ["சூடாமணி", "நாகை", "நாகப்பட்டின"]),
    ("ஆதித்த கரிகாலன் எந்தக் கோட்டைக்கு விருந்துக்கு அழைக்கப்பட்டான்?", ["கடம்பூர்"]),
    ("வந்தியத்தேவன் பழையாறைக்குச் சென்று யாரிடம் விவரங்களைச் சொன்னான்?", ["குந்தவை"]),
    ("கரிகாலனும் நந்தினியும் சந்திக்கக் கூடாது என்று நினைத்தவர்கள் யார்?", ["அநிருத்த", "குந்தவை"]),
    ("பூங்குழலியின் உறவினன் யார்?", ["அமுதன்", "சேந்தன்"]),
    # about the book itself: answered from its generated description (duplex/overview.py)
    ("பொன்னியின் செல்வன் பற்றி உங்களுக்கு ஏதாவது தெரியுமா?", ["கல்கி", "சோழ", "அருள்மொழி", "மொழிபெயர்ப்பு"]),
    ("இந்த புத்தகத்தை எழுதியவர் யார்?", ["கல்கி"]),
]
BOOK_EN = [
    ("Whom did Kundavai send Vandiya Devan to?", ["Karikala"]),
    ("Who rescued the Prince when he had a fever in the sea?", ["Poonkuzlali"]),
    ("How many ships were sent to arrest Prince Arulmozli?", ["two", "Two", "2"]),
    ("Where did Poonkuzlali take the Prince?", ["Choodamani", "Nagai"]),
    ("To which fort was Aditya Karikala invited for a banquet?", ["Kadamboor"]),
    ("To whom did Vandiya Devan report the details at Pazlayarai?", ["Kundavai"]),
    ("Who believed that Karikala and Nandini should not meet?", ["Anirudda", "Kundavai"]),
    ("Who is Poonkuzlali's cousin?", ["Amudan"]),
    ("Do you know anything about Ponniyin Selvan?", ["Kalki", "Chozla", "Arulmozli", "translation"]),
    ("Who wrote this book?", ["Kalki"]),
]


def tamil_groups() -> list[tuple[str, str, list]]:
    qs = json.loads((ROOT / "data" / "rag_eval" / "questions.json").read_text())["questions"]
    pick = lambda test: [(q["q"], None if q["doc"] is None else q["accept"]) for q in qs if test(q["doc"])]   # noqa: E731
    return [("Tamil questions over the Tamil file", "ta", pick(lambda d: d and d.endswith("_ta.txt"))),
            ("Tamil questions over the English file", "ta", pick(lambda d: d and d.endswith("_en.txt"))),
            ("Tamil questions the files cannot answer", "ta", pick(lambda d: d is None)),
            ("Tamil questions garbled as by speech recognition", "ta", GARBLED)]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--only", choices=["ta", "en"])
    ap.add_argument("--no-examples", action="store_true", help="leave the worked examples out of the prompt")
    args = ap.parse_args()
    hub, http, tmp = open_hub()
    groups = tamil_groups() + [("English questions over the Tamil file", "en", OVER_TAMIL),
                               ("English questions over English files", "en", OVER_ENGLISH)]
    if any(c.doc == BOOK for c in hub.kb.chunks):
        groups += [("Tamil questions about the novel", "ta", BOOK_TA), ("English questions about the novel", "en", BOOK_EN)]
    print(f"SINGLE QUESTIONS [examples {'off' if args.no_examples else 'on'}]")
    for name, lang, cases in groups:
        if args.only and lang != args.only:
            continue
        right = romanised = total = 0
        for question, accept in cases:
            for _ in range(args.repeat):
                text, hits, _ = await ask(hub, http, lang, question, [], Thread(), examples=not args.no_examples)
                mixed = lang == "en" and bool(ROMANISED.search(text))
                ok = declined(text, lang) if accept is None else (
                    any(x in text for x in accept) and not declined(text, lang) and not mixed)
                right += ok
                romanised += mixed
                total += 1
                if args.show or not ok:
                    print(f"  {'OK  ' if ok else 'MISS'} {question}\n        -> {text[:150]}"
                          f"   (top passage: {hits[0].chunk.heading[:24] if hits else '-'})")
        extra = f"; {romanised} answers in Tamil written with English letters" if lang == "en" else ""
        print(f"  {name}: {right}/{total} right{extra}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
