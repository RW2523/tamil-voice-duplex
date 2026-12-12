"""A second opinion on each answer before it is spoken: is what it says written in the passages?

The answering model sometimes states what the passages do not ("Can sick leave be carried
over?" answered "no" from a rule about casual leave; "what was her name?" answered with a
name from a nearby passage). Asked to check its own answer it mostly agrees with itself;
a different model disagrees more usefully, but reads Tamil less well and rejects some
right Tamil answers ("இரண்டு ஆண்டுகளுக்கு ஒருமுறை" against "every 2 years"). Measured on 171
answers taken from the real pipeline, 149 right and 22 wrong or invented:

    rule for rejecting an answer                       right answers kept   bad answers caught
    Sarvam 30B says no to its own answer                   141-149 of 149        4-7 of 22
    Sarvam 30B is less than 80% sure of it                     140                 12
    Sarvam 30B is less than 90% sure of it                     128                 18
    Qwen3 30B says no (with the examples below)              145-146              11-13
    Qwen3 says no AND Sarvam is less than 90% sure             148                 10      <- used
    Qwen3 says no AND Sarvam is less than 80% sure             149                  8
    (Qwen3 given an English translation of the answer         141-146             10-11)

End to end, Qwen3's verdict alone cost more than that table suggests, because the right
answers it rejects are rejected every time: Tamil answers about the novel fell from 27 to
23 of 30 for three more invented answers declined. Hence the two-model rule.

Tried on 2026-12-05 against the answers the check still lets through, on 298 first sentences
from the question bank (262 right, 36 wrong or invented), then end to end on 464 answers:

    change                                               alone                     end to end
    four more examples, of a true fact said about the    21 of 36 caught (was 16)   14 wrong of 464
      wrong thing ("earned leave" from the casual-leave                              (13 without)
      rule)
    a stricter instruction (same subject as the          18 caught, 3 more right    not run
      question)                                          answers doubted
    a second question, asked without the answer: "do     5 of 36 caught             not run
      the passages answer this question at all?"

None earned its place. What gets through is read wrongly by both models in the same way: a
fact that is in the passages, said about its neighbour ("Chandrama -- Manimekalai's maid",
two entries after Nandini, given as Nandini's maid).

So: the other model already running on the machine (by default the Qwen3 30B server on
:8355) is asked once per answer, about 0.17 s; only if it says no is the answering model
asked how sure it is. It fails open: if the checker is missing, slow or says something
unexpected, the answer is spoken unchecked.
"""
from __future__ import annotations

import logging
import math
import time

import httpx

log = logging.getLogger("duplex.check")

SYSTEM = ("You are a strict fact checker. You get document passages, a question and an answer; they may be in Tamil or "
          "English. Decide whether the key fact in the answer (the name, number, place, reason, or the yes or no) is "
          "written in the passages. A passage about the same topic or the same people is not enough: the fact itself must "
          "be there, and about the very thing the question asks. Reply yes if it is written there, no if it is not.")
_LIBRARY = ("[1] நூலக நேரம்: நூலகம் செவ்வாய் முதல் ஞாயிறு வரை காலை 8 மணி முதல் இரவு 7 மணி வரை திறந்திருக்கும். திங்கள் விடுமுறை.\n"
            "[2] புத்தகம் எடுத்தல்: ஒரு உறுப்பினர் ஒரே நேரத்தில் 4 புத்தகங்கள் எடுக்கலாம். குறிப்புப் புத்தகங்களை வீட்டிற்கு எடுத்துச் செல்ல முடியாது.")
_STORY = ("[1] The Lost Ring: Meena lost her ring at the river. A fisherman found it in his net and gave it to the village "
          "head, Raman. Raman sent his son Kumar to Meena's house to return it.\n"
          "[2] Main characters: Meena, a weaver's daughter. Raman, the village head. Kumar, his son. Valli, Meena's friend.")


def _turn(passages: str, question: str, answer: str) -> str:
    return f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer: {answer}\n\nIs the key fact of the answer written in the passages?"


EXAMPLES = [
    (_turn(_LIBRARY, "How many books can a member borrow at a time?", "A member can borrow 4 books at a time."), "yes"),
    (_turn(_LIBRARY, "Can magazines be taken home?", "No, magazines cannot be taken home."), "no"),
    (_turn(_STORY, "மோதிரத்தைக் கண்டெடுத்தவர் யார்?", "ஒரு மீனவர் அதைக் கண்டெடுத்தார்."), "yes"),
    (_turn(_STORY, "அந்த மீனவரின் பெயர் என்ன?", "அந்த மீனவரின் பெயர் குமார்."), "no"),
    (_turn(_LIBRARY, "Is the library open on Mondays?", "No, Monday is a holiday."), "yes"),
    (_turn(_STORY, "Did Kumar go to Meena's house?", "Yes, Kumar went to Meena's house."), "no"),
    (_turn(_STORY, "ராமன் யாரை மீனாவின் வீட்டுக்கு அனுப்பினார்?", "தன் மகன் குமாரை அனுப்பினார்."), "yes"),
    (_turn(_LIBRARY, "நூலகம் பொது விடுமுறை நாட்களில் திறந்திருக்குமா?", "இல்லை, பொது விடுமுறை நாட்களில் நூலகம் திறக்காது."), "no"),
]


# The answering model's own confidence, asked without examples (with them it was no better).
OWN_SYSTEM = ("You are a strict fact checker. You get document passages, a question and an answer; they may be in Tamil or "
              "English. Decide whether the key fact in the answer (the name, number, place, reason, or the yes or no) is "
              "written in the passages. A passage about the same topic is not enough: the fact itself must be there. "
              "Reply yes if it is written there, no if it is not.")


def own_messages(passages: str, question: str, answer: str) -> list[dict]:
    return [{"role": "system", "content": OWN_SYSTEM}, {"role": "user", "content": _turn(passages, question, answer)}]


def yes_share(top_logprobs: list[dict]) -> float | None:
    """Probability of "yes" against "no" from the first token's alternatives (None if neither is there)."""
    yes = sum(math.exp(t["logprob"]) for t in top_logprobs if t["token"].strip().lower().startswith("yes"))
    no = sum(math.exp(t["logprob"]) for t in top_logprobs if t["token"].strip().lower().startswith("no"))
    return yes / (yes + no) if yes + no > 0 else None


def messages(passages: str, question: str, answer: str) -> list[dict]:
    out = [{"role": "system", "content": SYSTEM}]
    for user, verdict in EXAMPLES:
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": verdict}]
    return out + [{"role": "user", "content": _turn(passages, question, answer)}]


# ----------------------------------------------------------------------------- later sentences
# A later sentence of the same answer leans on the sentences before it ("He is also ..."), and
# the answer ends before the first one the check turns down (ModelHub.answer_supported).
#
# Measured 2026-12-07 on answers to "who is ...?" and "tell me about ..." for every character
# of a novel, later sentences labelled by hand against the passages: 131 of them (two sets, the
# second labelled before the check saw it), 101 right and 30 wrong. A wrong one gives the
# passage's fact to the wrong person, turns a relation round ("Amudan's mother. Mandakini's
# sister" -> "mother of Amudan and Mandakini") or mangles a name.
#
#   asked once, as written (before):   19-21 of the 30 wrong ones spoken, 94-97 of the 101 right ones
#   as below (now):                      6-7 of the 30 wrong ones spoken,  85-86 of the 101 right ones
#
#   * A Tamil sentence over English passages is put into English first (ModelHub.in_english:
#     Agaram, together with the sentences before it so that it knows who அவர் is; names as the
#     documents spell them) and that is checked. As written, the checker turned down 2 of 12
#     wrong Tamil sentences; in English 8 to 10, and one or two more right ones. About 0.45 s (0.7 s
#     at most), spent while the sentence before is being spoken: no silence between sentences
#     in 15 live answers.
#   * A sentence checked as written (an English answer) is asked about twice, the passages in
#     either order, and a "no" either way ends the answer: the checker's word on one sentence
#     changes from one asking to the next (the same 7 wrong sentences: 2 to 5 turned down).
#     Both askings run together, about 0.15 s.
# Tried and left out: a stricter prompt ("everything the sentence says", with examples of the
# three mistakes) turned down 10 of 19 wrong sentences as written and 4 of 70 right ones, and
# in translation no more wrong ones than the plain prompt but more right ones; the answering
# model's own yes-share on a later sentence does not separate right from wrong (0.08-0.62 for
# wrong ones, mostly below 0.5 for right ones too); translating the sentence alone made "He"
# of a woman, and telling the checker to disregard he and she, or writing "they", lost more
# right sentences. Still spoken: a wrong word the translator smooths over ("காவற்பெண் தாய்"
# comes back as "guardian mother"), kin terms it renders loosely, and a wrong person's deed
# when both askings accept it ("He once saved the prince's life").
def _next_turn(passages: str, question: str, said: str, sentence: str) -> str:
    return (f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer so far: {said}\nNext sentence: {sentence}\n\n"
            "Is the key fact of the next sentence written in the passages?")


NEXT_EXAMPLES = [
    (_next_turn(_STORY, "Who is Raman?", "Raman is the village head.", "He sent his son Kumar to return the ring."), "yes"),
    (_next_turn(_STORY, "மீனா யார்?", "மீனா ஒரு நெசவாளரின் மகள்.", "அவள் ஒரு சிறந்த பாடகியும் ஆவாள்."), "no"),
    (_next_turn(_LIBRARY, "நூலகம் எப்போது திறந்திருக்கும்?", "நூலகம் செவ்வாய் முதல் ஞாயிறு வரை திறந்திருக்கும்.", "திங்கள் விடுமுறை."), "yes"),
    (_next_turn(_STORY, "Who is Kumar?", "Kumar is Raman's son.", "He later became the village head himself."), "no"),
]

# ----------------------------------------------------------------------------- a second reader
# Shown a wrong answer, the checker tends to agree with it: both models read "Manimekalai --
# Kandamaran's younger sister and daughter of Kadamboor Sambuvaraya" and both accepted
# "Kandamaran" as her father. Asked the same question WITHOUT the answer, the checker reads the
# passage correctly far more often than it catches the mistake afterwards. So it answers first,
# on its own, while the answer is being written, and the two are compared (2026-12-05).
#
# On 287 recorded first sentences: it said "not stated" for 0 of 261 right answers; it differed
# from 13 of 26 wrong or invented ones (none of which the yes/no check had caught); it differed
# from 17 right ones, 4 times because it misread itself and otherwise because two true things
# were said about the same person.
#
# Knowing that the two differ is the reliable part. Deciding who is right is not a matter of
# confidence: the answering model's own confidence picks correctly about two times in three,
# an either-or question to it 10 times in 16, and the checker asked either-or always picks by
# position. What does tell is repetition: a reader that has misread seldom misreads the same
# way when the passages are put in the other order (`ModelHub.settle`, which settles 26 of 31
# hand-labelled disagreements correctly). Used only where it proved reliable: English passages,
# first questions (not follow-ups), readings that are not a bare yes or no and are in English.
#
# End to end on the final code (right answers / wrong ones by the automatic count; several of
# the "wrong" are the right person with the name garbled in Tamil):
#     question bank (464 answers)                       371 right, 13 wrong   (no second reader: 370, 14)
#     unseen questions, first set (148)                 109 right,  2 wrong   (100, 13)
#     unseen questions, second set (76)                  54 right,  2 wrong   (54, 4)
#     unseen questions, third set (78)                   47 right,  4 wrong   (47, 4)
#     live, first set (65 questions)                     37 of 39 answered right, none wrong in substance
#     live, third set (39 questions)                     23 of 32 right, 7 declined, 2 garbled names
# The later sets show little or no gain from it: read the first as an upper bound.
# It costs about 0.3 s before the first audio on every checked answer, and about a second
# more on the roughly one turn in ten where the two readers differ.
# (Tried: telling the second reader that questions come from speech and may be misheard. It
# then answered "What does a blinking red light mean on the pure VR?", a misheard "purifier",
# instead of finding nothing; but on the two unseen sets wrong answers went from 5 to 8, so
# it was not kept. A misheard word can therefore make it decline an answer that was right.)
# What it does not catch: mistakes both models make reading alone ("Who is Arinjaya Chozla's
# brother?" from "Sundara Chozla's father, King Gandara Aditya's younger brother": both say
# Sundara Chozla, about one time in two), answers that need two entries put together
# ("Murugaiyyan's father" from "Kodi Karai lighthouse keeper's son"), and, over Tamil passages
# where it is not used, a true rule applied to the wrong thing ("earned leave" from the
# casual-leave rule).
#
# After a decline (2026-12-07). The answering model, writing a full answer under its rules,
# declines relations a list states the other way round ("Murugaiyyan -- Poonkuzlali's brother",
# asked "Who is Murugaiyyan's sister?"); a rule about it in its prompt changed nothing and
# Tamil examples of it made answers worse. Asked for a bare name, as the second reader is, it
# finds them. So a decline is looked at again when the second reader has an answer
# (`ModelHub.after_decline`): the second reader must give it again with the passages in the
# other order, the answering model must give it in the short form at least once, and the
# sentence then written must pass the yes/no check. A second reading made only of the
# question's words ("Amudan's mother" for "Who is Sendan Amudan's mother?") counts as none.
# All five question sets, two runs each (712 answerable answers, 170 that the files do not
# state), before -> after, with the name spelling of `glossary.respell_tamil` in the same step:
#     answerable     640 right, 53 declined, 19 wrong  ->  659 right, 43 declined, 10 wrong
#     not stated     160 declined, 10 wrong            ->  159 declined, 11 wrong
#     newest set     59 right, 15 declined, 4 wrong    ->  69 right, 9 declined, 0 wrong   (78 answers)
# It runs on about one turn in twenty-five (35 of 882) and that turn takes about 0.8 s longer
# (1.8 s against 1.0 s; 2.1 s when the answer is taken). Of 11 answers taken, 9 were right and
# 2 were misreads both models share: "Nandini is over seventy years old" and "Arinjaya Chozla
# died in AD 957" from "Arinjaya (AD 957) ruled for short periods". Without the yes/no check
# on the written sentence it also took "Kodi Karai is Murugaiyyan's father" and "Malayaman is
# Kundavai's father"; with "any two of the three further readings" it took more.
# (These totals were taken before two small later steps, which changed none of the recorded
# answers: the second reading is shown to the answering model with the document's spelling of
# its names, and `glossary.name_alone`.)
# Comparing runs: the checker on port 8355 does not give the same reading for the same prompt
# from one hour to the next (39 of 120 stored prompts read differently two hours later, at
# temperature 0; it is another project's server), so a single question flips between runs
# with no change in the code. Only totals over a few hundred answers mean anything.
# Still declined though stated: relations both models misread when alone ("Vaani Ammai's son",
# "Aditya Karikala's mother"), follow-up questions and questions garbled by speech recognition
# that match nothing, and a few where the answering model declines again when shown the
# second reading it should write around.
# ----------------------------------------------------------------------------- Tamil passages, and the next passages
# Measured 2026-12-08 on a Tamil novel of 7,700 passages (scripts/book_eval.py; 83 questions
# the rules below were looked at on, 45 written afterwards by someone else, each asked twice).
# 162 first answers were recorded with what every candidate check said of them, 118 right and
# 44 wrong:
#
#     rule for rejecting a first answer                       right ones lost   wrong ones caught
#     checker says no AND the answering model < 90% sure (was)       0 of 118        10 of 44
#     checker says no                                                1               22      <- used
#     checker says no, asked in either order of the passages         5               25
#     answering model < 95% sure                                     8               19
#     the answering model's short reading differs, both orders      17               25
#
# The two-model rule exists because the checker misreads a Tamil answer against ENGLISH
# passages. Answer and passages both in Tamil it does not, so there its "no" stands alone
# (`Settings.check_no_stands_ta`). What it then does: of 55 answers rejected over Tamil
# passages in 422, 41 were wrong; after the second attempt 12 of those were right, 21 declined
# and 8 wrong again, and of the 14 right ones rejected 7 stayed right, 4 were declined and 3
# became wrong.
#
# The next passages (`Settings.rag_more`). For 23 of the 83 questions the passage with the
# answer is not among the three shown: the reranker has it 4th to 6th for 6, lower for 6, and
# for 11 it is not among the candidates at all. Showing five passages every time is no
# answer to that: 123 right and 36 wrong of 166 against 122 and 31, a quarter of a second
# slower, because the model misreads more with more in view. So only when the bot is about
# to say "not in my documents" (its own decline, or a rejected answer) are the next three
# read, once, and only those the reranker still rates a match (0.35); what is written from
# them must pass the checker's "no" whatever the language. On the first set that turn came
# up 16 times in 176 and gave 4 right answers and no wrong one (3 and 1 with five passages);
# it takes about 1.4 s longer than a decline. Over a short handbook nothing else scores 0.35,
# so nothing changes there.
#
# Both together, right / declined / wrong:
#     first set  (166 answerable)   122 / 13 / 31  ->  125 / 16 / 25   (a second run: 119 / 15 / 32)
#     second set (90 answerable)     64 /  6 / 20  ->   68 /  8 / 14
#     not in the book (10 + 10)      16 of 20 declined  ->  28 of 30
# Two runs of the same code differ by about as much as the first set's gain, so read these as
# "fewer wrong answers, about as many right ones". The other sets did not move (follow-ups
# 91 of 96, handbook and manual answers and the yes/no declines as before).
# Tried and left out: the answering model's bare short answer first, the sentence written
# around it (the short answer is right LESS often than the full one over Tamil passages: 85
# against 101 of 126, and 48 against 62 of 82 on the second set, and it never says NONE);
# that short answer as a second reader (table above); a wider candidate pool on every search
# (40 by meaning and 40 by wording: the passage is among the top three for 61 instead of 60,
# for twice the reranking time). What is still wrong, about one book answer in six, the checker
# accepts too: a neighbouring fact given for the one asked ("the commander of Thanjai fort" ->
# the elder brother, who is named in the same scene), mostly when the right passage is not shown.
READ_SYSTEM = ("You get document passages and a question; they may be in Tamil or English. Answer the question from the "
               "passages alone, in English, in at most six words: just the name or names, the number, the place or the "
               "time, as the passage gives it. Do not calculate anything and do not write a sentence. Read carefully who "
               "or what each sentence is about. If the passages do not state the answer about exactly what the question "
               "asks, reply NONE.")
_CAST = ("[1] Main characters: Raman, the Elder, Velu -- The village head, Meena's uncle.\n"
         "[2] Main characters: Kumar -- Raman's son and brother of Valli. A boatman.\n"
         "[3] The Lost Ring: Meena lost her ring at the river. A fisherman found it in his net.")
_LEAVE = ("[1] Casual leave: Employees get 12 days of casual leave a year. Unused casual leave cannot be carried over to "
          "the next year.\n"
          "[2] Sick leave: Employees get 10 days of sick leave a year. A medical certificate is needed for more than three days.")


def _read_turn(passages: str, question: str) -> str:
    return f"Passages:\n{passages}\n\nQuestion: {question}"


READ_EXAMPLES = [
    (_read_turn(_LIBRARY, "How many books can a member borrow at a time?"), "4"),
    (_read_turn(_LEAVE, "How many days of earned leave do employees get?"), "NONE"),
    (_read_turn(_CAST, "குமாரின் தந்தை யார்?"), "Raman"),
    (_read_turn(_CAST, "Whose uncle is Raman?"), "Meena's"),
    (_read_turn(_LEAVE, "நோய் விடுப்பை அடுத்த வருடத்துக்கு மாற்ற முடியுமா?"), "NONE"),
    (_read_turn(_CAST, "மோதிரத்தைக் கண்டெடுத்தவர் யார்?"), "A fisherman"),
    (_read_turn(_CAST, "How old is Meena?"), "NONE"),
    (_read_turn(_LIBRARY, "Is the library open on Mondays?"), "No"),
]
AGREE_SYSTEM = ("You get a question and two answers to it, A and B. They may be in Tamil or English, and one may be a full "
                "sentence while the other is only a name or a number. Decide whether A and B agree. They agree if they "
                "give the same person, thing, number, or yes/no; different spellings of one name are the same name, and "
                "when both describe the same person with different facts that can both be true, they agree. They disagree "
                "if they name different people or things, give different numbers, or one says yes and the other no. "
                "Reply yes if they agree, no if they disagree.")


def _agree_turn(question: str, a: str, b: str) -> str:
    return f"Question: {question}\nA: {a}\nB: {b}\n\nDo A and B agree?"


AGREE_EXAMPLES = [
    (_agree_turn("குமாரின் தந்தை யார்?", "குமாரின் தந்தை ராமன்.", "Raman"), "yes"),
    (_agree_turn("Who is Valli's brother?", "Valli's brother is Velu.", "Kumar"), "no"),
    (_agree_turn("நூலகம் எத்தனை மணிக்கு திறக்கும்?", "காலை எட்டு மணிக்கு.", "8 in the morning"), "yes"),
    (_agree_turn("மீனாவின் மாமா யார்?", "மீனாவின் மாமா குமார்.", "Raman, the Elder"), "no"),
    (_agree_turn("How many books can a member borrow?", "A member can borrow 4 books at a time.", "4"), "yes"),
    (_agree_turn("ராமன் யார்?", "ராமன் மீனாவின் மாமா.", "The village head"), "yes"),
    (_agree_turn("Who found the ring?", "Kumar found the ring.", "A fisherman"), "no"),
    (_agree_turn("Is the library open on Mondays?", "No, Monday is a holiday.", "No"), "yes"),
    # one of several that the other lists, or the same thing with less detail: they agree
    (_agree_turn("ராமன் யாருடைய மாமா?", "ராமன் மீனாவின் மாமா.", "Meena's and Valli's"), "yes"),
    (_agree_turn("When is the library open?", "The library is open from 8 in the morning to 7 at night.",
                 "8 AM to 7 PM, Tuesday to Sunday"), "yes"),
]


def read_messages(passages: str, question: str) -> list[dict]:
    """The second reader's prompt, for any model: answer the question in a few English words."""
    return _shots(READ_SYSTEM, READ_EXAMPLES, _read_turn(passages, question))


def not_stated(reading: str) -> bool:
    """The second reader found no answer in the passages."""
    return reading.strip().upper().startswith("NONE")


def bare_yes_no(reading: str) -> bool:
    """The second reading is only "yes" or "no". Such readings are not compared: on yes/no
    questions the two models were each wrong about as often as the other ("Do family members
    get the check-up for free?": the answer "No, at half price" against a reading of "Yes")."""
    return reading.strip().rstrip(".!").lower() in ("yes", "no")


def _shots(system: str, examples: list[tuple[str, str]], last: str) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for user, verdict in examples:
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": verdict}]
    return out + [{"role": "user", "content": last}]


class AnswerCheck:
    """`supported()` -> True (written in the passages), False (not), None (no verdict: unchecked)."""

    def __init__(self, url: str, model: str, extra: dict, timeout_s: float) -> None:
        self.url, self.model, self.extra, self.timeout_s = url.rstrip("/"), model, extra, timeout_s
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=0.5))
        self._down_until = 0.0                      # after a failure, do not try again for a while

    async def _ask(self, msgs: list[dict]) -> bool | None:
        """The checker's yes (True) or no (False); None if it gave no verdict.

        Only the word is read. Token probabilities would allow a stricter threshold, but this
        TensorRT-LLM server fails requests that ask for them while it is serving another one
        ("token_ids and logprobs have different lengths"), and the request it fails is not
        always the one that asked: a plain check running beside it was refused too. The server
        is shared with another project, so they are not asked for."""
        if not self.url or time.monotonic() < self._down_until:
            return None
        try:
            r = await self._http.post(f"{self.url}/chat/completions", json={
                "model": self.model, "messages": msgs, "max_tokens": 3, "temperature": 0, **self.extra})
            r.raise_for_status()
            word = (r.json()["choices"][0]["message"]["content"] or "").strip().lower()
        except Exception as exc:
            # Not running at all: leave it alone for a minute. A slow or refused request: this
            # answer goes unchecked and the next one is tried again almost at once.
            wait = 60.0 if isinstance(exc, httpx.ConnectError) else 3.0
            self._down_until = time.monotonic() + wait
            log.warning("answer check unavailable, answers go unchecked for %d s: %r", wait, exc)
            return None
        return True if word.startswith("yes") else False if word.startswith("no") else None

    async def read(self, passages: str, question: str) -> str:
        """The checker's own short answer to the question, in English ("NONE" if it finds none;
        "" if it could not be asked)."""
        if not self.url or time.monotonic() < self._down_until:
            return ""
        try:
            r = await self._http.post(f"{self.url}/chat/completions", json={
                "model": self.model, "messages": _shots(READ_SYSTEM, READ_EXAMPLES, _read_turn(passages, question)),
                "max_tokens": 18, "temperature": 0, **self.extra})
            r.raise_for_status()
            text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:
            log.warning("second reading unavailable: %r", exc)
            return ""
        text = text.splitlines()[0].strip() if text else ""
        # Asked for English; a reading in Tamil is the passage copied out, often cut short by
        # the length limit, and compared badly with the answer ("புதன் மற்றும் வெள" against the
        # same two days written in full). It is not used.
        return "" if any("\u0b80" <= ch <= "\u0bff" for ch in text.split("(")[0]) else text

    async def agree(self, question: str, answer: str, reading: str) -> bool | None:
        """Do the spoken answer and the second reading say the same thing?"""
        return await self._ask(_shots(AGREE_SYSTEM, AGREE_EXAMPLES, _agree_turn(question, answer, reading)))

    async def supported(self, passages: str, question: str, answer: str, said: str = "") -> bool | None:
        """Is `answer` written in the passages? `said`: the sentences of the same answer that
        came before it, if it is not the first."""
        if said:
            return await self._ask(_shots(SYSTEM, NEXT_EXAMPLES, _next_turn(passages, question, said, answer)))
        return await self._ask(messages(passages, question, answer))
