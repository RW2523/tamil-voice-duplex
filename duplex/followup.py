"""Follow-up questions: "and after that?", "why?", "which days?".

Such a question names nothing to search for, and on its own it matches whatever
passage happens to share its few words. Three things make it work:

  1. a standalone rewrite of the question, written in English by the answering model
     from the conversation (in English it resolved the reference in most cases; asked
     to rewrite in Tamil it mostly returned the follow-up unchanged);
  2. the previous turn's passages and their neighbours carried forward as candidates
     (the answer to "what after the warranty ends?" sits in the section after the
     warranty section);
  3. scoring passages against the rewrite and against the previous question read
     together with the new one.

The rewrite costs a model call, so it runs only when the question looks as if it
leans on the conversation: it is short, or it contains a word that points backwards.

A third question in a row ("how did they take him there?") leans on a follow-up that
itself named nothing. So each follow-up's spelled-out form is remembered (`Thread`),
and the next rewrite reads the previous question together with it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Thread:
    """What a conversation carries from one question to the next."""
    last_doc: str = ""                                      # document the last answer came from
    last_hits: list[str] = field(default_factory=list)      # passages the last answer was given
    spelled: dict[str, str] = field(default_factory=dict)   # follow-up as asked -> spelled out in full (English)
    english: dict[str, str] = field(default_factory=dict)   # Tamil question or answer -> its English meaning

    def clear(self) -> None:
        self.last_doc, self.last_hits = "", []
        self.spelled.clear()
        self.english.clear()


POINTERS = {
    "ta": {"அது", "அதை", "அதன்", "அதற்கு", "அதில்", "அதனால்", "அதுவும்", "அவர்", "அவரை", "அவருக்கு", "அவரது", "அவர்கள்",
           "அவர்களை", "அவன்", "அவனை", "அவள்", "அவளை", "அவை", "இது", "இதை", "அந்த", "அங்கே", "அங்கு", "அப்போது",
           "அப்புறம்", "மற்ற", "வேறு", "ஏன்", "எதற்காக", "மேலும்", "அதே"},
    "en": {"it", "its", "they", "them", "their", "he", "him", "his", "she", "her", "that", "those", "there", "then",
           "why", "also", "else", "other", "others", "same", "one", "ones"},
}
SHORT = 4          # a question of this many words or fewer is treated as leaning on the conversation
# Words that, left in an English rewrite, show that it still points at the conversation.
PRONOUNS = {"it", "its", "they", "them", "their", "he", "him", "his", "she", "her", "there", "that", "those",
            "this", "these"}


# "Then what did Nandini do?" names someone and still continues the conversation.
SEQUENCE = {"பிறகு", "பின்னர்", "பின்பு", "அடுத்து", "அடுத்ததாக", "then", "next", "after", "afterwards", "later"}
# Letters the recogniser swaps freely; folded before a spoken word is compared with a name.
_FOLD = str.maketrans({"ண": "ந", "ன": "ந", "ற": "ர", "ள": "ல", "ழ": "ல"})
_ENDINGS = ("ன்", "ர்", "ம்", "ள்")          # கரிகாலன் -> கரிகால: the stem the case endings attach to
NAME_LEN = 5                                 # shorter stems are everyday words too (கரை, கோடி)
# A document's name list also holds words that are not names ("Akka", "Friday").
EVERYDAY = {"அக்கா", "அம்மா", "அம்மை", "அப்பா", "தம்பி", "தங்கை", "அண்ணா", "பாட்டி", "தாத்தா", "அதிகமா", "ஆங்கில",
            "வெள்ளிக்கிழமை", "கூத்து", "திண்ணை", "செல்வ", "இந்தியா", "friday", "english", "american", "india",
            "thambi", "thaye", "thiru", "aiyyo", "oldman-granddad"}
_EVERYDAY = {w.translate(_FOLD) for w in EVERYDAY}


def name_stems(names, lang: str) -> set[str]:
    """What to look for in a question, for each word of each name the documents know."""
    stems = set()
    for name in names:
        for part in name.split():
            if lang == "ta":
                part = next((part[: -len(e)] for e in _ENDINGS if part.endswith(e)), part).translate(_FOLD)
            else:
                part = part.lower()
            if len(part) >= NAME_LEN and part not in _EVERYDAY:
                stems.add(part)
    return stems


def leans_on_conversation(question: str, lang: str, stems: set[str] | None = None) -> bool:
    """`stems` (see `name_stems`): the names the documents know. A short question that
    names who it is about ("நந்தினி யாருடைய மனைவி?") stands on its own. Treated as a
    follow-up it was rewritten from the conversation, and the rewrite got it wrong:
    "வந்தியத்தேவன் யார்" came back as "Who is the daughter-in-law?", and "நந்தினி
    யாருடைய மனைவி" as "Who is Nandhini's wife?" (scripts/followup_eval.py --only new:
    6 of 18 right before, 12 of 18 with this; real follow-ups unchanged at 123 of 126)."""
    words = [w for w in re.split(r"[\s,.?!;:]+", question.lower()) if w]
    if any(w in POINTERS[lang] for w in words):
        return True
    if len(words) > SHORT:
        return False
    if stems and len(words) >= 2 and not any(w in SEQUENCE for w in words):
        folded = [w.translate(_FOLD) for w in words] if lang == "ta" else words
        if any(w.startswith(stem) for w in folded for stem in stems):
            return False
    return True


def unresolved(english: str) -> bool:
    """An English rewrite that is still too short to stand alone or still has a pronoun in it."""
    words = [w for w in re.split(r"[\s,.?!;:]+", english.lower()) if w]
    return len(words) <= SHORT or any(w in PRONOUNS for w in words)


# A Tamil conversation is rewritten in two passes. Asked to turn a Tamil follow-up into a
# complete English question in one go, the model translated it and left the pronoun in
# ("அவன் அங்கே போனானா?" -> "Did he go there?"). So:
#   1. Tamil -> English, with the English meaning of the earlier turn in brackets beside
#      it, so that there are English names to pick up;
#   2. if a word like it/he/there is still left, the English rewrite below is run on the
#      result, over the earlier turn in English ("Did Vandiya Devan go to Karikala?").
# The second pass runs for about half of the follow-ups and takes 0.15-0.25 s.
# The sentence about the question word is there because, with the earlier question in
# view, "எதில் கொண்டு சென்றார்கள்?" (in what?) came back as the earlier "where ...?".
SYSTEM = {
    "ta": ("Read the conversation and the new Tamil question. Each earlier line is given in Tamil with its English "
           "meaning in brackets. Write the new question in English as one complete question that can be understood "
           "without the conversation. Replace words like it, they, he, she, there, that with the person or thing they "
           "refer to, taken from the conversation. The new question asks something new: keep its own question word "
           "(who, what, where, when, why, how, in what, how many) and do not repeat the earlier question. "
           "Do not answer the question. Output only the English question."),
    "en": ("Read the conversation and the new question. Rewrite the new question as one complete question that can be "
           "understood without the conversation. Replace words like it, they, he, there with what they refer to. "
           "Do not answer the question. If the new question is already complete, write it again unchanged. "
           "Output only the question."),
}
SHOTS = {
    "ta": [("சென்னையிலிருந்து கோவைக்கு ரயில் கட்டணம் எவ்வளவு? (How much is the train fare from Chennai to Coimbatore?)",
            "நானூறு ரூபாய். (Four hundred rupees.)", "பஸ்ஸில் போனால்?", "How much is the bus fare from Chennai to Coimbatore?"),
           ("நூலகம் எத்தனை மணிக்கு திறக்கும்? (When does the library open?)", "காலை ஒன்பது மணிக்கு. (At nine in the morning.)",
            "எந்த நாட்களில்?", "On which days is the library open?"),
           ("ராமன் யாரை திருமணம் செய்தான்? (Whom did Rama marry?)", "சீதையை. (Sita.)", "அவள் யாருடைய மகள்?", "Whose daughter was Sita?"),
           ("பள்ளி கட்டணம் எவ்வளவு? (How much is the school fee?)", "ஐயாயிரம் ரூபாய். (Five thousand rupees.)",
            "இன்று வானிலை எப்படி இருக்கிறது?", "What is the weather like today?"),
           ("கடன் வட்டி விகிதம் எவ்வளவு? (What is the loan interest rate?)", "எட்டு சதவீதம். (Eight percent.)",
            "அதைத் திருப்பிச் செலுத்தாவிட்டால் என்ன ஆகும்?", "What happens if the loan is not repaid?"),
           ("அரசர் தூதுவனை எங்கே அனுப்பினார்? (Where did the king send the messenger?)", "மதுரைக்கு. (To Madurai.)",
            "எதற்காக?", "Why did the king send the messenger to Madurai?"),
           ("எதற்காக? (Why did the king send the messenger to Madurai?)",
            "பாண்டிய மன்னனுடன் சமாதானம் பேசுவதற்காக. (To talk peace with the Pandya king.)",
            "அவன் எதில் போனான்?", "In what did the messenger travel to Madurai?"),
           ("வங்கிக் கணக்கு தொடங்க என்ன வேண்டும்? (What is needed to open a bank account?)", "ஆதார் அட்டை. (An Aadhaar card.)",
            "அதை எங்கே கொடுக்க வேண்டும்?", "Where should the Aadhaar card be submitted to open a bank account?")],
    "en": [("How much is the train fare from Chennai to Coimbatore?", "Four hundred rupees.", "And by bus?",
            "How much is the bus fare from Chennai to Coimbatore?"),
           ("When does the library open?", "At nine in the morning.", "When does it close?", "When does the library close?"),
           ("Whom did Rama marry?", "Sita.", "Whose daughter was she?", "Whose daughter was Sita?"),
           ("How much is the school fee?", "Five thousand rupees.", "What is the weather like today?", "What is the weather like today?"),
           ("What is the loan interest rate?", "Eight percent.", "What happens if it is not repaid?",
            "What happens if the loan is not repaid?")],
}
ENGLISH_ONLY = "root ::= [a-zA-Z0-9 \\n.,!?;:()%/'$&-]+"


def _turn(q1: str, a1: str, q2: str) -> str:
    return f"Conversation:\nUser: {q1}\nAssistant: {a1}\n\nNew question: {q2}"


def last_exchange(history: list[dict]) -> tuple[str, str]:
    """(previous question, the answer it got), "" where there is none."""
    q1 = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    a1 = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
    return q1, a1


def rewrite_messages(q1: str, a1: str, question: str, lang: str) -> list[dict]:
    """Chat messages asking for the standalone English form of `question`, which
    followed the exchange `q1` / `a1`. For "ta", `q1` and `a1` are the Tamil lines with
    their English meaning in brackets; for "en" everything is English."""
    msgs = [{"role": "system", "content": SYSTEM[lang]}]
    for s1, sa, s2, out in SHOTS[lang]:
        msgs += [{"role": "user", "content": _turn(s1, sa, s2)}, {"role": "assistant", "content": out}]
    return msgs + [{"role": "user", "content": _turn(q1, a1, question)}]
