"""Follow-up question test: conversations where the second (and third) question only
makes sense in the light of what came before ("and after that?", "why?", "where to?").

Runs the real search and prompt code against a temporary COPY of the knowledge base
with the two test files added, so the live index is never touched. Prints, for each
follow-up, whether the passage that holds the answer reached the LLM and whether the
answer was right.

    .venv/bin/python scripts/followup_eval.py [--repeat 2] [--show] [--only en|ta|third|new]
"""
from __future__ import annotations

import argparse
import asyncio
import shutil

from _evalkit import ROMANISED, ask, declined, open_hub
from duplex.followup import Thread

NO_EN = ["cannot", "can not", "not be", "No,", "No."]
AMC_TA = ["பராமரிப்பு", "தொள்ளாயிரத்து", "2,999", "2999"]
VIHARA_TA = ["சூடாமணி", "நாகை", "நாகப்பட்டின"]
# (language, the questions in order, for each follow-up: (text the right passage contains,
#  fragments of an acceptable answer[, fragments a right answer must not contain]))
CASES = [
    ("ta", ["தண்ணீர் சுத்திகரிப்பானுக்கு உத்தரவாதம் எத்தனை மாதம்?", "அது முடிந்த பிறகு என்ன செய்யலாம்?"],
     [("annual maintenance contract", AMC_TA)]),
    ("ta", ["ஒரு வருடத்திற்கு எத்தனை நாள் தற்செயல் விடுப்பு கிடைக்கும்?", "அதை அடுத்த வருடத்துக்கு மாற்ற முடியுமா?"],
     [("அடுத்த வருடத்திற்கு மாற்ற முடியாது", ["முடியாது", "இயலாது"])]),
    ("ta", ["ஃபில்டரை எத்தனை மாதத்துக்கு ஒரு முறை மாற்ற வேண்டும்?", "வேறு நிறுவன ஃபில்டர் போட்டால் என்ன ஆகும்?"],
     [("cancels the warranty", ["உத்தரவாத", "ரத்து", "வாரண்டி"])]),
    ("ta", ["மகப்பேறு விடுப்பு எத்தனை வாரம்?", "தந்தையருக்கு எவ்வளவு?"], [("தந்தைமை விடுப்பு", ["10", "பத்து"])]),
    ("ta", ["வீட்டிலிருந்து வேலை செய்ய எந்த நாட்களில் அனுமதி உண்டு?", "மற்ற நாட்களில் என்ன செய்ய வேண்டும்?"],
     [("மற்ற நாட்களில் அலுவலகத்திற்கு வர வேண்டும்", ["அலுவலக"])]),
    ("ta", ["வாடிக்கையாளர் சேவை மையம் எத்தனை மணி முதல் எத்தனை மணி வரை இயங்கும்?", "வாரத்தில் எந்த நாட்களில்?"],
     [("Monday to Saturday", ["திங்கள்", "சனி"])]),
    ("ta", ["கடலில் காய்ச்சலுடன் இருந்த இளவரசரைக் காப்பாற்றியது யார்?", "அவர்கள் அவரை எங்கே கொண்டு சென்றார்கள்?"],
     [("Choodamani", VIHARA_TA)]),
    ("ta", ["குந்தவை வந்தியத்தேவனை யாரிடம் அனுப்பினாள்?", "எதற்காக அனுப்பினாள்?"],
     [("Kundavai sent Vandiya Devan to Karikala", ["நந்தினி", "தடு", "தவிர்"])]),
    ("ta", ["பயிற்சிக் காலம் எத்தனை மாதம்?", "அது முடிந்ததும் என்ன நடக்கும்?"], [("பணி நிரந்தரம்", ["நிரந்தர"])]),
    ("ta", ["வேலையை விட்டு விலக எத்தனை நாள் முன்னறிவிப்பு கொடுக்க வேண்டும்?", "மடிக்கணினியை எப்போது திருப்பிக் கொடுக்க வேண்டும்?"],
     [("மடிக்கணினியைத் திருப்பி", ["மூன்று", "3"])]),
    ("en", ["How long is the warranty on the water purifier?", "What can I do after it ends?"],
     [("annual maintenance contract", ["maintenance contract", "2,999", "two thousand"])]),
    ("en", ["Who carried the Prince when he had a fever in the sea?", "Where did they take him?"],
     [("Choodamani", ["Choodamani", "Nagai", "Vihara"])]),
    # control: a new, self-contained question must not be dragged back to the old topic
    ("ta", ["தண்ணீர் சுத்திகரிப்பானுக்கு உத்தரவாதம் எத்தனை மாதம்?", "கேண்டீனில் மதிய உணவு எவ்வளவு ரூபாய்?"],
     [("மதிய உணவு 45", ["45", "நாற்பத்தைந்து", "நாற்பத்து ஐந்து"])]),
    ("ta", ["பயிற்சிக் காலம் எத்தனை மாதம்?", "இளவரசர் அருள்மொழியை கைது செய்ய எத்தனை கப்பல்கள் அனுப்பப்பட்டன?"],
     [("two armed ships", ["இரண்டு"])]),
    # English questions answered from Tamil passages
    ("en", ["How many days of casual leave do employees get in a year?", "Can they carry it over to the next year?"],
     [("அடுத்த வருடத்திற்கு மாற்ற முடியாது", NO_EN)]),
    ("en", ["How long is maternity leave?", "And for fathers?"], [("தந்தைமை விடுப்பு", ["10", "ten"])]),
    ("en", ["On which days can employees work from home?", "What about the other days?"], [("மற்ற நாட்களில்", ["office"])]),
    ("en", ["How long is the probation period for new employees?", "What happens after it ends?"],
     [("பணி நிரந்தரம்", ["permanent", "confirm", "regular"])]),
    ("en", ["How many days of sick leave are there in a year?", "When do they need a medical certificate?"],
     [("மருத்துவச் சான்றிதழ்", ["three", "3"])]),
    ("en", ["How much does lunch cost in the office canteen?", "Is tea free there?"], [("தேநீர் இலவசம்", ["free", "Yes"])]),
    ("en", ["In which months is the performance review held?", "Which one decides the salary raise?"],
     [("சம்பள உயர்வு", ["April"], ["October"])]),
    ("en", ["How many days of notice must an employee give to resign?", "And when should they return the laptop?"],
     [("மடிக்கணினியைத் திருப்பி", ["three", "3"])]),
    ("en", ["When is the annual health check-up held?", "Is it free for family members too?"], [("பாதி கட்டணத்தில்", ["half"])]),
    ("en", ["How much is the monthly travel allowance?", "How is it paid?"], [("பயணப்படி", ["salary"])]),
    # three questions in a row: the third leans on a follow-up
    ("ta", ["ஒரு வருடத்திற்கு எத்தனை நாள் தற்செயல் விடுப்பு கிடைக்கும்?", "அதை அடுத்த வருடத்துக்கு மாற்ற முடியுமா?",
            "அதை எடுக்க யாரிடம் சொல்ல வேண்டும்?"],
     [("அடுத்த வருடத்திற்கு மாற்ற முடியாது", ["முடியாது", "இயலாது"]), ("மேலாளரிடம்", ["மேலாள"])]),
    ("ta", ["செயல்திறன் மதிப்பீடு வருடத்திற்கு எத்தனை முறை நடக்கும்?", "எந்த மாதங்களில்?", "அவற்றில் எது சம்பள உயர்வை முடிவு செய்யும்?"],
     [("ஏப்ரல் மற்றும் அக்டோபர்", ["அக்டோபர்"]), ("சம்பள உயர்வு", ["ஏப்ரல்"], ["அக்டோபர்"])]),
    ("ta", ["கேண்டீனில் மதிய உணவு எவ்வளவு ரூபாய்?", "தேநீர் எவ்வளவு?", "அது எப்போது கிடைக்கும்?"],
     [("தேநீர் இலவசம்", ["இலவச"]), ("தேநீர் இலவசம்", ["காலை", "மாலை"])]),
    ("ta", ["தண்ணீர் சுத்திகரிப்பானுக்கு உத்தரவாதம் எத்தனை மாதம்?", "அது முடிந்த பிறகு என்ன செய்யலாம்?", "அதில் என்னென்ன கிடைக்கும்?"],
     [("annual maintenance contract", AMC_TA), ("two service visits", ["இரண்டு", "சேவை", "ஃபில்டர்", "வடிகட்டி"])]),
    ("ta", ["கடலில் காய்ச்சலுடன் இருந்த இளவரசரைக் காப்பாற்றியது யார்?", "அவர்கள் அவரை எங்கே கொண்டு சென்றார்கள்?",
            "எதில் கொண்டு சென்றார்கள்?"],
     [("Choodamani", VIHARA_TA), ("in her boat", ["படகு", "படகில்"])]),
    ("en", ["How long is the warranty on the water purifier?", "What can I do after it ends?", "What does it include?"],
     [("annual maintenance contract", ["maintenance contract", "2,999", "two thousand"]),
      ("two service visits", ["service visits", "two service", "filters"])]),
    ("en", ["Who carried the Prince when he had a fever in the sea?", "Where did they take him?", "How did they take him there?"],
     [("Choodamani", ["Choodamani", "Nagai", "Vihara"]), ("in her boat", ["boat"])]),
    ("en", ["How many days of casual leave do employees get in a year?", "Can they carry it over to the next year?",
            "Whom should they inform before taking it?"],
     [("அடுத்த வருடத்திற்கு மாற்ற முடியாது", NO_EN), ("மேலாளரிடம்", ["manager"])]),
    ("en", ["How often is the performance review held?", "In which months?", "Which of them decides the salary raise?"],
     [("ஏப்ரல் மற்றும் அக்டோபர்", ["October"]), ("சம்பள உயர்வு", ["April"], ["October"])]),
]
# Not follow-ups: a short second question that names who it is about must be answered on
# its own, whatever was asked before it ("வந்தியத்தேவன் யார்" was once searched as "Who is
# the daughter-in-law?"). Need the novel (pm1013.pdf) in the knowledge base.
NEW_SUBJECT = [
    ("ta", ["காவிரி ஆற்றில் அருள்மொழியைக் காப்பாற்றிய பெண் யார்?", "நந்தினி யாருடைய மனைவி?"],
     [("Pazluvoor", ["பழுவூர்", "பழுவேட்டரைய"])]),
    ("ta", ["பயிற்சிக் காலம் எத்தனை மாதம்?", "குந்தவை யாருடைய மகள்?"], [("Kundavai", ["சுந்தர"])]),
    ("ta", ["நந்தினி யாருடைய மனைவி?", "வந்தியத்தேவன் யார்?"],
     [("Vandiya Devan", ["வாணர்", "வல்லவரைய", "தூத", "உளவ", "நண்ப"], ["மனைவி"])]),
    ("ta", ["மகப்பேறு விடுப்பு எத்தனை வாரம்?", "பூங்குழலி எங்கே வாழ்கிறாள்?"], [("Poonkuzlali", ["கோடிக்கரை", "கலங்கரை"])]),
    ("en", ["How long is maternity leave?", "Who is Kundavai?"], [("Kundavai", ["Sundara", "sister", "princess", "daughter"])]),
    ("en", ["Who is Kundavai?", "Whose wife is Nandini?"], [("Pazluvoor", ["Pazluvoor"])]),
]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--context", default="question", choices=["full", "question", "none"])
    ap.add_argument("--no-examples", action="store_true", help="leave the worked examples out of the prompt")
    ap.add_argument("--only", choices=["ta", "en", "third", "new"],
                    help="Tamil cases, English cases, three-question cases, or the new-subject cases")
    args = ap.parse_args()
    hub, http, tmp = open_hub()
    score: dict[str, list[int]] = {}
    has_novel = any(c.doc == "pm1013.pdf" for c in hub.kb.chunks)
    cases = NEW_SUBJECT if args.only == "new" else CASES + (NEW_SUBJECT if has_novel and not args.only else [])
    for lang, questions, checks in cases:
        if args.only in ("ta", "en") and lang != args.only or args.only == "third" and len(questions) < 3:
            continue
        for _ in range(args.repeat):
            history: list[dict] = []
            thread = Thread()
            before, _, _ = await ask(hub, http, lang, questions[0], history, thread, args.context, not args.no_examples)
            for n, (question, check) in enumerate(zip(questions[1:], checks), 2):
                needle, accept, reject = (*check, [])[:3]
                text, hits, info = await ask(hub, http, lang, question, history, thread, args.context, not args.no_examples)
                got = any(needle in h.chunk.text or needle in h.chunk.heading for h in hits)
                # Said the previous answer again (unless that sentence answers this question too).
                repeated = text.strip(" .") == before.strip(" .") and not any(x in before for x in accept)
                echoed = any(len(q.split()) >= 3 and q.rstrip("?. ") in text for q in questions[:n - 1])   # a question read back
                ok = (any(x in text for x in accept) and not any(x in text for x in reject) and not repeated and not echoed
                      and not declined(text, lang) and not (lang == "en" and ROMANISED.search(text)))
                kind = "new subject" if (lang, questions, checks) in NEW_SUBJECT else f"question {n}"
                tally = score.setdefault(f"{'Tamil' if lang == 'ta' else 'English'}, {kind}", [0, 0, 0])
                tally[0] += got
                tally[1] += ok
                tally[2] += 1
                if args.show or not ok:
                    print(f"\n[{lang}] {' | '.join(questions[:n - 1])}\n     -> {before[:90]}"
                          f"\n     follow-up {n}: {question}   (searched as: {info.get('standalone', '-')})"
                          f"\n     passage reached LLM: {got}   answer {'RIGHT' if ok else 'WRONG'}: {text[:150]}"
                          f"\n     passages: {[(h.chunk.heading[:24], round(h.score, 2)) for h in hits]}")
                before = text
    print(f"\nFOLLOW-UPS [{args.context} history, examples {'off' if args.no_examples else 'on'}]")
    for name in sorted(score):
        got, ok, total = score[name]
        print(f"  {name}: right passage reached the LLM {got}/{total}; answer right {ok}/{total}")
    print(f"  all: answer right {sum(v[1] for v in score.values())}/{sum(v[2] for v in score.values())}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
