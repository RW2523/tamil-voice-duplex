"""The grounded prompt: question + retrieved passages -> a short spoken answer.

The passages may be Tamil or English; the answer is always in the conversation
language. The refusal sentence is fixed so it can be recognised (tests, UI) and so
the model has an exact thing to say instead of improvising a guess.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from .config import LLMBackend
from .followup import last_exchange, leans_on_conversation
from .rag import Hit

REFUSAL = {
    "ta": "மன்னிக்கவும், அந்தத் தகவல் என்னிடம் உள்ள ஆவணங்களில் இல்லை.",
    "en": "Sorry, that information is not in my documents.",
}

# Spoken when no answer could be produced at all (the model server down or not responding).
SORRY = {
    "ta": "மன்னிக்கவும், இப்போது பதில் சொல்ல முடியவில்லை. சிறிது நேரம் கழித்து மறுபடி கேளுங்கள்.",
    "en": "Sorry, I cannot answer right now. Please try again in a moment.",
}

# A seventh rule ("if the passages say something is not possible, that is the answer") was
# tried and removed: negatives were answered 6/6 with or without it, while questions with
# speech-recognition slips dropped from 14/28 to 11/28. Every extra rule that mentions
# missing information makes the model readier to say its refusal line.
RULES = {
    "ta": (
        "நீங்கள் ஒரு தமிழ் குரல் உதவியாளர். உங்கள் பதில் சத்தமாக வாசிக்கப்படும். "
        "ஒவ்வொரு கேள்வியுடனும் சில ஆவணப் பகுதிகள் கொடுக்கப்படும்; அவை தமிழிலோ ஆங்கிலத்திலோ இருக்கலாம்.\n"
        "விதிகள்:\n"
        "1. ஆவணப் பகுதிகளில் உள்ள தகவலை மட்டும் வைத்து பதில் சொல்லுங்கள். உங்கள் சொந்த அறிவைப் பயன்படுத்தவோ ஊகிக்கவோ வேண்டாம்.\n"
        "2. பதில் ஆவணப் பகுதிகளில் இல்லையென்றால், இதை மட்டும் சொல்லுங்கள்: \"{refusal}\"\n"
        "3. எப்போதும் தமிழில் பதில் சொல்லுங்கள், பகுதி ஆங்கிலத்தில் இருந்தாலும். ஆங்கிலப் பெயர்களைத் தமிழ் எழுத்தில் எழுதுங்கள்.\n"
        "4. ஒன்று அல்லது இரண்டு சிறிய வாக்கியங்கள் போதும். பட்டியல், குறியீடுகள், மார்க்டவுன் வேண்டாம்.\n"
        "5. வணக்கம், நன்றி போன்ற சாதாரண உரையாடலுக்கு இயல்பாகச் சுருக்கமாகப் பதில் சொல்லலாம்.\n"
        "6. கேள்வி பேச்சிலிருந்து எழுத்தாக மாற்றப்பட்டது; அதில் சிறு எழுத்துப் பிழைகள் இருக்கலாம். "
        "ஒலியில் ஒத்த சொல்லாகப் புரிந்துகொண்டு, பகுதிகளில் பதில் இருந்தால் சொல்லுங்கள்."
    ),
    "en": (
        "You are a voice assistant. Your reply will be read aloud. "
        "Each question comes with a few document passages, which may be in Tamil or English.\n"
        "Rules:\n"
        "1. Answer only from the information in the passages. Do not use your own knowledge and do not guess.\n"
        "2. If the passages do not contain the answer, say only this: \"{refusal}\"\n"
        "3. Always answer in English, even when the passage is in Tamil.\n"
        "4. One or two short sentences are enough. No lists, symbols or markdown.\n"
        "5. For small talk such as greetings or thanks, reply naturally and briefly.\n"
        "6. The question was transcribed from speech and may contain small spelling errors. "
        "Read a misspelt word as the similar-sounding one, and answer if the passages contain the answer."
    ),
}

REMINDER = {"ta": "(பதிலைத் தமிழில் மட்டும் சொல்லுங்கள்.)", "en": "(Answer in English only.)"}

# For the second attempt after the two readers disagreed and the second reading won (check.py).
HINT = {"ta": "(ஆவணப் பகுதிகளை மறுபடி கவனமாகப் படித்ததில் கிடைத்த பதில்: {hint}. பகுதிகளில் அது சரியாக இருந்தால், "
              "அதையே ஒரு சிறிய வாக்கியத்தில் சொல்லுங்கள்.)",
        "en": "(A second, careful reading of the passages gives: {hint}. If the passages bear that out, say it in one "
              "short sentence.)"}
PREVIOUS = {"ta": "முந்தைய கேள்வி", "en": "Earlier question"}
CUE = {"ta": "பதில்:", "en": "Answer:"}        # appended when an answer has to be asked for again

LABELS = {"ta": ("ஆவணப் பகுதிகள்", "கேள்வி", "(பொருத்தமான ஆவணப் பகுதி எதுவும் கிடைக்கவில்லை)"),
          "en": ("Document passages", "Question", "(no relevant passage was found)")}


# Worked examples, shown to the model as earlier turns of the conversation.
#
# English questions over Tamil passages were the weak direction: of 27 questions about a
# Tamil handbook 16 were answered properly and of 10 follow-ups 3. The rest came back as
# Tamil written in English letters ("transfer panna mudiyaathu"), which no script grammar
# can stop, or as the refusal line for a plain "no, that is not allowed". An extra rule
# against it changed little (19 and 4). A few examples of the job done properly gave 26
# and 10, with shorter answers. The examples are about a library, on purpose unlike any
# uploaded file, and they are identical in every request so the server caches them.
# (Tried: a near-miss question as the refusal example, "What is the fine for returning a
# book late?". It did not stop "earned leave" being answered from the casual-leave
# passage, and it made the model refuse one question it had been answering.)
#
# In Tamil the examples earn their place on questions garbled by speech recognition
# ("முனரிவிப்பு" for முன்னறிவிப்பு): two of them show a misspelt question answered anyway.
# Sixteen such questions, three samples each: 38 of 48 answered without the examples,
# 45 with. One passage is in English, as in a mixed knowledge base. They are used only
# when the best passage is Tamil (see `build_messages`).
_EXAMPLE_PASSAGES = {
    "en": ("[1] நூலக நேரம்: நூலகம் செவ்வாய் முதல் ஞாயிறு வரை காலை 8 மணி முதல் இரவு 7 மணி வரை திறந்திருக்கும். திங்கள் விடுமுறை.\n"
           "[2] புத்தகம் எடுத்தல்: ஒரு உறுப்பினர் ஒரே நேரத்தில் 4 புத்தகங்கள் எடுக்கலாம். அவற்றை 21 நாட்களுக்குள் திருப்பித் தர வேண்டும். "
           "குறிப்புப் புத்தகங்களை வீட்டிற்கு எடுத்துச் செல்ல முடியாது.\n"
           "[3] உறுப்பினர் கட்டணம்: வருடாந்திர உறுப்பினர் கட்டணம் 300 ரூபாய். மாணவர்களுக்கு பாதி கட்டணம்."),
    "ta": ("[1] நூலக நேரம்: நூலகம் செவ்வாய் முதல் ஞாயிறு வரை காலை 8 மணி முதல் இரவு 7 மணி வரை திறந்திருக்கும். திங்கள் விடுமுறை.\n"
           "[2] Borrowing books: A member can borrow 4 books at a time. They must be returned within 21 days. "
           "Reference books cannot be taken home.\n"
           "[3] உறுப்பினர் கட்டணம்: வருடாந்திர உறுப்பினர் கட்டணம் 300 ரூபாய். மாணவர்களுக்கு பாதி கட்டணம்."),
}
EXAMPLES = {
    "en": [("How many books can a member borrow at a time?", "A member can borrow 4 books at a time."),
           ("Can members borrow magazines?", REFUSAL["en"]),
           ("Can reference books be taken home?", "No, reference books cannot be taken home."),
           ("Is the library open on Mondays?", "No, Monday is a holiday."),
           ("Is there parking at the library?", REFUSAL["en"])],
    "ta": [("ஒரு உறுப்பினர் ஒரே நேரத்தில் எத்தனை புத்தகங்கள் எடுக்கலாம்?", "ஒரு உறுப்பினர் ஒரே நேரத்தில் 4 புத்தகங்கள் எடுக்கலாம்."),
           ("புத்தகங்களை மறுபடி புதுப்பித்துக் கொள்ளலாமா?", REFUSAL["ta"]),
           ("நூலகம் எந்த நால் விடுமுரை?", "திங்கள் விடுமுறை."),                       # misspelt, as speech recognition leaves it
           ("குறிப்புப் புத்தகங்களை வீட்டிற்கு எடுத்துச் செல்லலாமா?", "இல்லை, குறிப்புப் புத்தகங்களை வீட்டிற்கு எடுத்துச் செல்ல முடியாது."),
           ("உருப்பினர் கட்டனம் மானவர்களுக்கு எவ்வளவு?", "மாணவர்களுக்கு பாதி கட்டணம்."),
           ("நூலகத்தில் வாகனம் நிறுத்த இடம் உண்டா?", REFUSAL["ta"])],
}
# English questions over an English passage get three more examples first, about a list of
# characters: a relation asked the other way round from how the list states it is answered
# ("Kumar -- ... brother of Valli" -> "Who is Valli's brother?"), one it does not state is
# declined. See `Settings.relation_examples` for what they change.
_CAST_PASSAGES = ("[1] Main characters: Kumar -- Raman's son and brother of Valli. A boatman.\n"
                  "[2] Main characters: Raman, the Elder -- The village head, Meena's uncle.\n"
                  "[3] The Lost Ring: Meena lost her ring at the river. A fisherman found it in his net and gave it to "
                  "the village head.")
CAST_EXAMPLES = [("Who is Valli's brother?", "Valli's brother is Kumar."),
                 ("Who is Raman's wife?", REFUSAL["en"]),
                 ("Who is Kumar's father?", "Kumar's father is Raman.")]
# Which examples, and in what order, was settled by measurement (scripts/decline_eval.py and
# answers_eval.py; "unstated" = yes/no questions the passages do not answer, which must be
# declined; "stated" = yes/no questions they do answer):
#                                        unstated declined   stated answered   English
#   no examples                               19/26              18/28          27/37
#   answers only, one refusal ("who is")       9/26              28/28          36/37
#   this set (two yes/no refusals)          16-17/26           26-28/28       35-36/37
#   refusals as near-misses, last           21-22/26             26/28        34-35/37
#   the count example last                  19-20/26           24-25/28         34/37
# Yes/no examples that are all answered teach the model to answer every yes/no question,
# stated or not. More, or closer, refusal examples make it refuse stated answers ("Can I
# use soap to clean the tank?"), and whatever example comes last leaks into answers.

# With the examples the model sometimes declines in its own words ("... என்று ஆவணப்
# பகுதிகளில் குறிப்பிடப்படவில்லை") instead of the fixed sentence; that still counts.
_REFUSAL_LIKE = {
    "ta": re.compile(r"ஆவண\S*(?:\s+\S+){0,3}\s+(?:இல்லை|குறிப்பிடப்படவில்லை|கொடுக்கப்படவில்லை|கிடைக்கவில்லை)"),
    # "... is not mentioned in the passages", "I do not have information about ... in my documents",
    # "The document passages do not contain information about ..."
    "en": re.compile(r"\b(?:not|no information) (?:\w+ ){0,3}in (?:my|the) (?:documents|passages)\b|"
                     r"\b(?:do|does) not (?:have|contain|mention|include|give|provide|say|state)\b[^.?!]*\b(?:documents?|passages?)\b|"
                     r"\b(?:documents?|passages?) (?:do|does) not (?:have|contain|mention|include|give|provide|say|state)\b", re.I),
}


def is_refusal(text: str, lang: str) -> bool:
    """The agent said the documents do not hold the answer."""
    return REFUSAL[lang].rstrip(".") in text or bool(_REFUSAL_LIKE[lang].search(text))


# Tamil written in English letters ("transfer panna mudiyaathu", "office-la"). The English
# script grammar lets it through, and read aloud by an English voice it is gibberish.
ROMANISED_TAMIL = re.compile(
    r"\b\w+-(?:la|ku|kku|oda|aa|padi|kulla|kaana)\b|"
    r"\b(?:panna|pannanum|mudiyaathu|irukku|illai|vendum|aagum|kidaikkum|irunthu|appuram|maathiri)\b", re.I)


def _flat(text: str) -> str:
    """Letters and digits only (Tamil vowel signs kept), for comparing two utterances."""
    return "".join(ch for ch in text if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def bad_answer(text: str, grounded: bool, lang: str, asked: list[str]) -> str:
    """Ways an answer goes wrong that are visible as it is written. Returns the reason, or
    "" if the text looks like an answer. `grounded`: it is being answered from passages;
    `asked`: the user's questions so far, the current one last.

      * the passages copied back, label and all;
      * the prompt's own closing line read out ("Answer in Tamil only.");
      * an English answer in Tamil spelt with English letters;
      * the question itself, or an earlier question, given back as the answer;
      * one phrase repeated over and over.
    The session asks once more when it sees one of these, then says the refusal line."""
    head = text.lstrip().lower()
    if grounded:
        if any(head.startswith(label[0].lower()) for label in LABELS.values()):
            return "copied the passages"
        said = _flat(text)
        if any(_flat(r) in said for r in REMINDER.values()):
            return "read the prompt back"
        if lang == "en" and ROMANISED_TAMIL.search(text):
            return "Tamil in English letters"
        # A question given back: found inside the answer, or one of the answer's sentences is
        # that question in slightly different spelling ("அந்தப் பெண்ணின்" for "அந்த பெண்ணின்").
        # (Only sentences that are themselves questions: "Yes, tea is free in the canteen." is
        # as close to "Is tea free in the canteen?" as an echo would be.)
        sentences = [_flat(x) for x in re.split(r"(?<=[.?!])\s+", text.strip()) if x.rstrip().endswith("?")]
        for i, q in enumerate(asked[-8:][::-1]):                 # the current question first
            if len(q.split()) < 3:
                continue
            fq = _flat(q)
            if fq in said or any(abs(len(x) - len(fq)) <= 6 and SequenceMatcher(None, x, fq).ratio() >= 0.85
                                 for x in sentences):
                return "repeated the question" if i == 0 else "read an earlier question back"
    w = text.split()
    if len(w) >= 9:
        grams = [" ".join(w[i:i + 3]) for i in range(len(w) - 2)]
        if max(grams.count(g) for g in set(grams[-12:])) >= 3:
            return "repeating itself"
    return ""


# "Who is Sendan Amudan's mother?" over a passage that says he "lived with his deaf-mute mother"
# came back as "அமுதன் தாயார்." (Amudan's mother), and the second reader said "Amudan's mother"
# too, so the two agreed. An answer to a who/what/where question that holds no word the question
# did not already have says nothing.
_ASKS = re.compile(r"\b(?:who|whom|whose|what|which|where|when|how)\b|யார்|யாரு|யாரை|யாரிட|என்ன|எது|எந்த|எங்க|எப்போ|எப்பொ|எத்தனை|எவ்வளவு", re.I)
_FILLER = {"is", "are", "was", "were", "the", "a", "an", "of", "and", "s", "it", "he", "she", "they", "his", "her", "to", "in",
           "ஆவார்", "ஆவாள்", "ஆவான்", "ஆகும்", "தான்", "என்பவர்", "ஒரு", "அவர்", "அவள்", "அவன்", "அது", "இது", "மற்றும்", "ஆவர்"}
_TOKEN = re.compile(r"[A-Za-z]+|[\u0b80-\u0bff]+|\d+")


def says_nothing(question: str, answer: str) -> bool:
    """`answer` to a who/what/where/how question is made only of the question's own words."""
    if not _ASKS.search(question) or is_refusal(answer, "ta") or is_refusal(answer, "en"):
        return False
    asked = {w.lower() for w in _TOKEN.findall(question)}

    def given(word: str) -> bool:
        """The word is one of the question's, perhaps with another ending (தாய் / தாயார்)."""
        for q in asked:
            same = next((i for i, (a, b) in enumerate(zip(word, q)) if a != b), min(len(word), len(q)))
            if same >= max(3, min(len(word), len(q)) - 1):
                return True
        return False
    words = [w.lower() for w in _TOKEN.findall(answer) if w.lower() not in _FILLER]
    return bool(words) and all(not w.isdigit() and given(w) for w in words)


def rules(lang: str) -> str:
    return RULES[lang].format(refusal=REFUSAL[lang])


def example_turns(lang: str) -> list[dict]:
    """The worked examples for `lang` as chat turns ([] if there are none)."""
    head, qlabel, _ = LABELS[lang]
    out: list[dict] = []
    for q, a in EXAMPLES.get(lang, []):
        out += [{"role": "user", "content": f"{head}:\n{_EXAMPLE_PASSAGES[lang]}\n\n{qlabel}: {q}\n{REMINDER[lang]}"},
                {"role": "assistant", "content": a}]
    return out


def cast_turns() -> list[dict]:
    """The character-list examples (English) as chat turns."""
    head, qlabel, _ = LABELS["en"]
    out: list[dict] = []
    for q, a in CAST_EXAMPLES:
        out += [{"role": "user", "content": f"{head}:\n{_CAST_PASSAGES}\n\n{qlabel}: {q}\n{REMINDER['en']}"},
                {"role": "assistant", "content": a}]
    return out


def passages_block(hits: list[Hit], lang: str, shown: list[str] | None = None) -> str:
    """`shown`, if given, is the text to put in the prompt for each passage (for
    instance with Tamil spellings written after the names); the heading is unchanged."""
    head, _, none = LABELS[lang]
    if not hits:
        return f"{head}:\n{none}"
    lines = []
    for i, h in enumerate(hits, 1):
        title = f"{h.chunk.heading}: " if h.chunk.heading else ""
        lines.append(f"[{i}] {title}{shown[i - 1] if shown else h.chunk.text}")
    return f"{head}:\n" + "\n".join(lines)


# Nothing in the documents matches the message: it is small talk, or a question the documents
# cannot answer. Shown the three nearest (irrelevant) passages under the usual rules, the model
# answered such questions from its own memory ("How old is Azlvar-adiyan?" -> "He is past
# seventy."), and nothing checked it, because there is no passage to check against. So this
# case gets its own prompt, without passages: chat if it is chat, the refusal line otherwise.
TALK_RULES = {
    "ta": ("நீங்கள் ஒரு தமிழ் குரல் உதவியாளர். உங்கள் பதில் சத்தமாக வாசிக்கப்படும். பயனர் பதிவேற்றிய ஆவணங்களில் உள்ள "
           "தகவலை மட்டுமே நீங்கள் சொல்வீர்கள். இந்தச் செய்திக்குப் பொருத்தமான பகுதி எதுவும் ஆவணங்களில் கிடைக்கவில்லை.\n"
           "விதிகள்:\n"
           "1. வணக்கம், நன்றி, நலம் விசாரித்தல், விடைபெறுதல், உங்களைப் பற்றிய கேள்வி போன்ற சாதாரண உரையாடலுக்கு "
           "இயல்பாக ஒரு சிறிய வாக்கியத்தில் தமிழில் பதில் சொல்லுங்கள்.\n"
           "2. வேறு எதைக் கேட்டாலும் (ஆட்கள், இடங்கள், எண்கள், கணக்கு, இன்றைய நாள், வானிலை, பொது அறிவு) உங்கள் சொந்த அறிவிலிருந்து பதில் "
           "சொல்லாமல், இதை மட்டும் சொல்லுங்கள்: \"{refusal}\""),
    "en": ("You are a voice assistant. Your reply will be read aloud. You only give information that is in the "
           "documents the user has uploaded. Nothing in the documents matches this message.\n"
           "Rules:\n"
           "1. For small talk such as a greeting, thanks, how are you, goodbye, or a question about yourself, reply "
           "naturally in one short sentence.\n"
           "2. For anything else (people, places, numbers, sums, today's date, the weather, general knowledge) do not answer from your own "
           "knowledge; say only this: \"{refusal}\""),
}
TALK_EXAMPLES = {
    "ta": [("வணக்கம்", "வணக்கம்! உங்கள் ஆவணங்களைப் பற்றி என்ன தெரிந்துகொள்ள விரும்புகிறீர்கள்?"),
           ("இந்தியாவின் தலைநகரம் எது?", REFUSAL["ta"]),
           ("நீங்கள் என்ன செய்வீர்கள்?", "நீங்கள் பதிவேற்றிய ஆவணங்களிலிருந்து உங்கள் கேள்விகளுக்குப் பதில் சொல்வேன்."),
           ("அவருக்கு எத்தனை வயது?", REFUSAL["ta"]),
           ("நான் பேசுவது கேட்கிறதா?", "ஆம், நன்றாகக் கேட்கிறது. சொல்லுங்கள்."),
           ("இருபது கூட்டல் முப்பது எவ்வளவு?", REFUSAL["ta"]),
           ("நன்றி", "மகிழ்ச்சி! வேறு ஏதாவது கேள்வி இருந்தால் கேளுங்கள்."),
           ("சரி, நான் கிளம்புகிறேன்", "சரி, போய் வாருங்கள்! மீண்டும் பேசலாம்.")],
    "en": [("Hello", "Hello! What would you like to know about your documents?"),
           ("What is the capital of India?", REFUSAL["en"]),
           ("What can you do?", "I can answer your questions from the documents you have uploaded."),
           ("How old is he?", REFUSAL["en"]),
           ("Can you hear me?", "Yes, I can hear you well. Go ahead."),
           ("What is twenty plus thirty?", REFUSAL["en"]),
           ("Thank you", "You're welcome! Ask me anything else you like."),
           ("Okay, I have to go now", "Goodbye! Come back any time.")],
}


# A greeting is small talk whatever the search finds. How well the best passage matches does
# not tell: "வணக்கம்" scored 0.03 against a glossary page and "Can you hear me?" 0.88 against a
# scene about hearing a voice, and both got "that is not in my documents". So the everyday
# phrases are recognised by what they are; anything else is left to the search.
_PHRASES = (
    r"hello|hi|hey|good (?:morning|afternoon|evening|night)|thanks?(?: you)?(?: (?:very much|a lot|so much))?|"
    r"bye|goodbye|good bye|see you(?: later)?|ok|okay|alright|how are you(?: doing)?|who are you|"
    r"what(?:'s| is) your name|what can you do|can you hear me|are you (?:there|a robot|an ai|a human)|"
    r"வணக்கம்|காலை வணக்கம்|மாலை வணக்கம்|இரவு வணக்கம்|ஹலோ|ஹாய்|நன்றி|மிக்க நன்றி|ரொம்ப நன்றி|சரி|"
    r"போய் வருகிறேன்|பிறகு பார்க்கலாம்|எப்படி இருக்கீங்க|எப்படி இருக்கிறீர்கள்|நலமா|நீங்கள் யார்|நீ யார்|"
    r"உங்கள் பெயர் என்ன|உன் பெயர் என்ன|(?:என் குரல் |நான் பேசுவது )?கேட்கிறதா|உங்களால் என்ன செய்ய முடியும்|நீங்கள் என்ன செய்வீர்கள்"
)
_SMALL_TALK = re.compile(rf"(?:(?:{_PHRASES})[\s,.!?]*)+", re.I)


def small_talk(text: str) -> bool:
    """The message is nothing but everyday phrases: a greeting, thanks, goodbye, "who are you?"."""
    return bool(_SMALL_TALK.fullmatch(text.strip()))


def talk_messages(backend: LLMBackend, question: str, lang: str = "ta") -> list[dict]:
    """The prompt for a message that no passage matches (see TALK_RULES)."""
    head = TALK_RULES[lang].format(refusal=REFUSAL[lang])
    turns: list[dict] = []
    for q, a in TALK_EXAMPLES[lang]:
        turns += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    turns.append({"role": "user", "content": question})
    if backend.system_prompt is None:
        return [{**turns[0], "content": f"{head}\n\n{turns[0]['content']}"}] + turns[1:]
    return [{"role": "system", "content": head}] + turns


def second_look(hits: list[Hit]) -> list[Hit]:
    """The passages as they are shown for a second attempt, after the check (duplex/check.py)
    has turned the first answer down: the same ones, the best match last, next to the question.

    A rejected first answer is usually taken from the wrong passage ("Whose daughter is
    Kundavai?" answered from a chapter about fisherfolk, with the list of characters as
    passage 1), so asking again the same way gives the same answer. Measured on 696 answers
    (232 questions three times; 585 the files answer, 111 they do not), 26 of them rejected;
    the second answer goes through the same check:

        after a rejection                      right   declined   wrong    not in the files: declined
        decline at once (before)                518       43        24            96 of 111
        ask again, warmer (0.5)                 523       36        26            96
        tell it the answer was not there        declines every time
        only the passages close to the best     523       37        25            96
        only the best passage                   521       39        25            96
        the two best, best last                 534       24        27            96
        all of them, best last                  532       29        24            96      <- used

    Best-last is not better as the first arrangement: 487 right instead of 518, with twice as
    many rejections. Also tried: a second attempt when the model itself declines although a
    passage matches well. It gained 4 answers and cost 3 questions the files do not answer."""
    return hits[::-1]


def build_messages(backend: LLMBackend, question: str, hits: list[Hit], history: list[dict],
                   lang: str = "ta", translated: str = "", shown: list[str] | None = None,
                   standalone: str = "", context: str = "full", examples: bool = True,
                   follow: bool | None = None, hint: str = "", relations: bool = False) -> list[dict]:
    """`history` holds earlier turns as plain question/answer text (no passages),
    so the context stays small however long the conversation runs.

    `translated` is the question in the other language. It is shown in brackets beside
    the question, but only when a retrieved passage is in that other language: there it
    lets the model match names across scripts (asked about வந்தியத்தேவன் over an English
    text, it could not find "Vandiya Devan" without it). Shown when every passage is
    already in the question's language it only distracts. Measured over 33 questions
    on three documents: this rule 33 right; always showing it 32; and dropping the
    passage headings as well, 30 with two copied or looping answers."""
    _, qlabel, _ = LABELS[lang]
    other = "en" if lang == "ta" else "ta"
    notes = []
    if standalone and standalone != question:        # a follow-up, spelled out in full
        notes.append(standalone)
    if translated and translated not in notes and any(h.chunk.lang == other for h in hits):
        notes.append(translated)
    also = f" ({' / '.join(notes)})" if notes else ""
    turn = f"{passages_block(hits, lang, shown)}\n\n{qlabel}: {question}{also}\n"
    if hint:
        turn += HINT[lang].format(hint=hint) + "\n"
    turn += REMINDER[lang]
    if context == "none":
        history = []
    elif context == "question":
        # The previous question goes along with a follow-up, so the model knows what the
        # conversation is about; earlier answers never do (it says them again). Only that
        # one question, only for a follow-up, and not if it was declined: with the last
        # two questions listed on every turn, the model twice gave one of them back as its
        # answer ("What is that woman's name?" -> the user's own earlier, misheard words).
        # (Without it altogether: follow-ups 80 of 84 right instead of 83.)
        asked, said = last_exchange(history)
        if follow is None:                      # the search decides, where there was one (it knows the names)
            follow = leans_on_conversation(question, lang)
        if asked and (standalone or follow) and not is_refusal(said, lang):
            turn = f"{PREVIOUS[lang]}: {asked}\n\n{turn}"
        history = []
    # The Tamil examples only go with a Tamil best passage. Over an English novel they cost
    # answers (eight Tamil questions, four samples each: 28 right without them, 24 with,
    # one of them an example read back); the English ones helped there too (20 -> 24).
    # Nor when the best passage is a document's description ("what files do you have?"): there
    # the model listed the examples' library passages as its documents. (English keeps its
    # examples even then; without them the answer came back in Tamil in English letters.)
    about = bool(hits) and hits[0].chunk.id.startswith("about:")
    shots = example_turns(lang) if examples and (lang == "en" or (hits and hits[0].chunk.lang == "ta" and not about)) else []
    if shots and relations and lang == "en" and hits and hits[0].chunk.lang == "en" and not about:
        shots = cast_turns() + shots
    if backend.system_prompt is None:
        # Model trained without a system role (Agaram): the rules ride in the first user turn.
        turns = shots + history + [{"role": "user", "content": turn}]
        return [{**turns[0], "content": f"{rules(lang)}\n\n{turns[0]['content']}"}] + turns[1:]
    return [{"role": "system", "content": rules(lang)}] + shots + history + [{"role": "user", "content": turn}]
