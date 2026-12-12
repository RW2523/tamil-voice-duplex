"""Runtime configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

SYSTEM_PROMPT_TA = (
    "நீங்கள் ஒரு நட்பான தமிழ் குரல் உதவியாளர். பயனர் உங்களுடன் குரலில் பேசுகிறார், "
    "உங்கள் பதில் சத்தமாக வாசிக்கப்படும். விதிகள்: "
    "எப்போதும் இயல்பான பேச்சுத் தமிழில், தமிழ் எழுத்துகளில் மட்டும் பதில் சொல்லுங்கள். "
    "ஒன்று முதல் மூன்று சிறிய வாக்கியங்களில் சுருக்கமாகப் பேசுங்கள். "
    "ஆங்கிலச் சொற்களையும் தமிழ் எழுத்தில் எழுதுங்கள். எண்களைச் சொற்களாக எழுதுங்கள். "
    "பட்டியல், குறியீடுகள், எமோஜி, மார்க்டவுன் எதுவும் வேண்டாம். "
    "தெரியாத விஷயத்தைத் தெரியாது என்று நேர்மையாகச் சொல்லுங்கள்."
)


SYSTEM_PROMPT_EN = (
    "You are a friendly voice assistant. The user is talking to you by voice and your reply "
    "will be read aloud. Rules: always reply in natural spoken English. Keep it to one to three "
    "short sentences. No lists, symbols, emoji or markdown. If you do not know something, say so honestly."
)


# Hard guarantee on the script of the reply. Left to itself the model answers in the
# language of the PASSAGE it read (English passage -> English reply in a Tamil
# conversation); with the script fenced off it translates instead, at no cost in speed.
SCRIPT_GRAMMAR = {
    # Allow-lists, not deny-lists: fencing off only the "other" language let the model
    # escape into a third script (an English-mode answer once came out in Bengali).
    # No brackets in Tamil replies: passages carry names as "Karikala (கரிகாலன்)", and with
    # brackets allowed the model sometimes copies the pattern ("நாகை (நாகை)") for the voice to read twice.
    "ta": "root ::= [\\u0b80-\\u0bff0-9 \\n.,!?;:%/-]+",          # Tamil letters, digits, punctuation
    "en": "root ::= [a-zA-Z0-9 \\n.,!?;:()%/'$&-]+",              # Latin letters, digits, punctuation
}


def chat_system_prompt(lang: str) -> str:
    return SYSTEM_PROMPT_EN if lang == "en" else SYSTEM_PROMPT_TA


@dataclass
class LLMBackend:
    name: str
    label: str
    url: str                       # OpenAI-compatible base, e.g. http://127.0.0.1:8201/v1
    model: str = "default"
    system_prompt: str | None = SYSTEM_PROMPT_TA
    extra: dict = field(default_factory=dict)
    max_tokens: int = 160
    temperature: float = 0.6
    grammar: bool = True           # llama.cpp servers accept a per-request output grammar


def llm_backends() -> dict[str, LLMBackend]:
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    return {
        "sarvam-30b": LLMBackend(
            # No repeat penalty here: tried at 1.1, it pushed the model off the passage's own
            # words and the answers turned long, slow and partly invented.
            "sarvam-30b", "Sarvam 30B (Q4_K_M)", "http://127.0.0.1:8201/v1", extra=dict(no_think)),
        # Agaram was trained without a system prompt and evaluated with greedy decoding.
        "agaram-2.5b": LLMBackend(
            "agaram-2.5b", "Agaram 2.5B (chat only, weak with documents)", "http://127.0.0.1:8202/v1",
            system_prompt=None, temperature=0.0, extra={"repeat_penalty": 1.1}),
        "sarvam-105b": LLMBackend(
            "sarvam-105b", "Sarvam 105B (Q4_K_M)", "http://127.0.0.1:8203/v1", extra=dict(no_think)),
        # Already resident on this machine (TensorRT-LLM); needs explicit stop ids.
        "qwen3-30b": LLMBackend(
            "qwen3-30b", "Qwen3 30B-A3B (baseline)", "http://127.0.0.1:8355/v1",
            model="nvidia/Qwen3-30B-A3B-FP4", grammar=False,
            extra={"stop_token_ids": [151645, 151643], **no_think}),
    }


@dataclass
class Settings:
    host: str = os.getenv("DUPLEX_HOST", "127.0.0.1")
    port: int = int(os.getenv("DUPLEX_PORT", "8200"))
    # Sarvam 30B answers from documents reliably (19/20 in reports/rag-answers.json);
    # Agaram copies passages and never declines, so it is not the default any more.
    llm: str = os.getenv("DUPLEX_LLM", "sarvam-30b")
    # Knowledge base: BGE-M3 matched Tamil questions to English passages 10/10
    # (Qwen3-Embedding-0.6B: 3/10), see reports/rag-retrieval.json.
    embed_model: str = os.getenv("DUPLEX_EMBED_MODEL", "BAAI/bge-m3")
    rag_dir: str = os.getenv("DUPLEX_RAG_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "rag_store"))
    # A PDF with bookmarks is indexed as a book (duplex/book.py): cut into sections at its
    # bookmarks, page headers and numbers taken out, paragraphs rejoined across pages, passages
    # of whole paragraphs under the titles of their chapter. "ta" = Tamil PDFs only, "all",
    # "off" = every PDF by the paragraph chunker. Tamil only by default: everything measured on
    # English files so far was measured with the paragraph chunker, and an English PDF uploaded
    # again should not come back cut differently until that has been measured too.
    book_chunks: str = os.getenv("DUPLEX_BOOK_CHUNKS", "ta")
    # Passage size for books, in characters: paragraphs are added up to the target, and one
    # paragraph over the limit is cut at sentence ends. Tried on the Tamil Ponniyin Selvan
    # (target/limit -> passages, share naming none of 24 main characters): 420/700 -> 10,790, 36%;
    # 600/900 -> 7,684, 27%; 800/1200 -> 5,755, 20%; 1100/1600 -> 4,144, 13%. Not yet compared
    # on questions.
    book_target: int = int(os.getenv("DUPLEX_BOOK_TARGET", "600"))
    book_limit: int = int(os.getenv("DUPLEX_BOOK_LIMIT", "900"))
    # Passages either side of a chosen book passage that are shown to the answering model with
    # it (same chapter only). 0 = the passage alone. Measured in scripts/book_eval.py.
    book_neighbours: int = int(os.getenv("DUPLEX_BOOK_NEIGHBOURS", "0"))
    # A passage from another file than the best one is shown only if it scores at least this
    # share of the best one's score (the reranker's 0..1). 0 = every top passage is shown.
    # (Tried as well: giving every file three candidates of its own in each search, so a large
    # book cannot take every place before the reranker: follow-ups 84 of 96 beside 85, no gain.)
    other_file_ratio: float = float(os.getenv("DUPLEX_OTHER_FILE_RATIO", "0.5"))
    rag_top_k: int = int(os.getenv("DUPLEX_RAG_TOP_K", "3"))
    rerank_model: str = os.getenv("DUPLEX_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    # (Tried: a larger second reranker, Qwen3-Reranker-4B, re-reading this one's top 8 and
    # deciding the three shown. Passage with the answer among the three shown:
    #                                        this one   + Qwen 4B on the top 8
    #   book, Tamil questions (83)              60          64   (5 gained, 1 lost)
    #   book, second set (45)                   42          43
    #   book, English questions (30)            18          17   (2 gained, 3 lost)
    #   handbook and manual (20)                20          20
    # It took 2.0 s for the 8 passages (a Tamil passage is ~660 of its tokens), 3.2 s for 12,
    # 5.2 s for 20, against 0.2 s for all candidates here, and held 8 to 9 GB. Every passage
    # it gained stood 4th to 6th here, which the next-passages step (`rag_more`) reads anyway
    # after a decline. Adding the two scores together was worse than either. Not adopted.)
    rag_candidates: int = int(os.getenv("DUPLEX_RAG_CANDIDATES", "10"))   # per search, before reranking
    # What reaches the reranker, measured on 464 answers (232 questions twice; 394 the files answer,
    # 70 they do not), wrong = said something the files do not say:
    #                                                        right  declined  wrong   whole search
    #   10 nearest passages per form of the question (before)  345      93      26       215 ms
    #   + names spelt as the documents spell them              354      92      18       215 ms
    #   + the 20 passages sharing most of its wording          361      92      11       277 ms   <- used
    #   (40 nearest + 20 by wording: 377 ms, not measured further)
    # The passage that holds the answer was often the 20th to 50th nearest in meaning (a list of
    # characters against forty scenes the character appears in) while the reranker, once shown
    # it, put it first; and the translator's spelling of a name ("Ravitasan" for the book's
    # "Ravidasa") made the reranker score the right passage 0.001.
    name_spelling: bool = os.getenv("DUPLEX_NAME_SPELLING", "1") == "1"
    rag_worded: int = int(os.getenv("DUPLEX_RAG_WORDED", "20"))           # more candidates, by shared wording; 0 = none
    # A passage that is a list of entries ("Name -- who that is. Name -- who that is. ...") is
    # judged by the reranker and shown to the models one entry at a time. 0 = whole passages.
    # Read as one paragraph such a list is read across its entries ("... Nandini is his adopted
    # sister. Chandrama -- Manimekalai's maid" gave "Chandrama is Nandini's maid", and the check
    # agreed). On 74 questions no tuning had seen, asked twice (116 answerable): whole passages
    # 97 right, 11 declined, 8 wrong; entry by entry 104, 6, 6. (Only showing the entries on
    # separate lines, without judging them separately, changed nothing.)
    split_entries: bool = os.getenv("DUPLEX_SPLIT_ENTRIES", "1") == "1"
    # The entries of list passages whose name the question contains always reach the reranker
    # (needs split_entries). 0 = only what the searches above find. "Who is Nandini?" has a
    # line of its own in the list of characters, but she is named in so many scenes that the
    # passage holding that line was neither among the 10 nearest in meaning nor among the 20
    # sharing most of the wording; the three scenes shown instead were scrambled into nonsense
    # and the turn was declined most of the time. Measurements: duplex/models.py, `_named_entries`.
    named_entries: int = int(os.getenv("DUPLEX_NAMED_ENTRIES", "6"))      # at most this many; 0 = off
    # Agaram translates questions between Tamil and English (it kept proper names where
    # Sarvam wrote "Zamorin" for "Pazhuvettarayar"); used only when the files are in the other language.
    translate_llm: str = os.getenv("DUPLEX_TRANSLATE_LLM", "agaram-2.5b")
    rag_temperature: float = float(os.getenv("DUPLEX_RAG_TEMPERATURE", "0.15"))
    # Second opinion on answers (duplex/check.py): an OpenAI-compatible server running a DIFFERENT model
    # from the answering one. Default: the Qwen3 30B TensorRT-LLM server of the EchoMind stack. "" = off.
    check_url: str = os.getenv("DUPLEX_CHECK_URL", "http://127.0.0.1:8355/v1")
    check_model: str = os.getenv("DUPLEX_CHECK_MODEL", "nvidia/Qwen3-30B-A3B-FP4")
    check_timeout_s: float = float(os.getenv("DUPLEX_CHECK_TIMEOUT_S", "1.5"))
    # Extra request fields for that server (TensorRT-LLM does not stop on Qwen's end token by itself).
    check_extra: str = os.getenv("DUPLEX_CHECK_EXTRA", '{"stop_token_ids": [151645, 151643], '
                                                       '"chat_template_kwargs": {"enable_thinking": false}}')
    # Best passage below this (the reranker's 0..1): nothing in the documents matches. The message
    # is small talk or a question the documents cannot answer, and gets the prompt for that
    # (ragprompt.TALK_RULES) instead of three irrelevant passages. Kept very low on purpose:
    # right answers to English questions over a Tamil file score as little as 0.02.
    no_match: float = float(os.getenv("DUPLEX_NO_MATCH", "0.01"))
    check_min_match: float = float(os.getenv("DUPLEX_CHECK_MIN_MATCH", "0.05"))   # below this there is too little to check against
    # Sentences after the first are checked too, and the answer stops before one the passages
    # do not support. 0 = only the first sentence is checked.
    check_every_sentence: bool = os.getenv("DUPLEX_CHECK_EVERY_SENTENCE", "1") == "1"
    # A later sentence of a Tamil answer over English passages is translated into English
    # (Agaram, about half a second, while the sentence before it is being spoken) and checked
    # in that form. 0 = checked as written. Why and what it costs: duplex/check.py, "Later sentences".
    check_later_in_english: bool = os.getenv("DUPLEX_CHECK_LATER_IN_ENGLISH", "1") == "1"
    # A later sentence that is checked as written (not in translation) is put to the checker
    # twice, with the passages in either order; a "no" either way ends the answer there.
    # 0 = asked once.
    check_later_twice: bool = os.getenv("DUPLEX_CHECK_LATER_TWICE", "1") == "1"
    # An answer is rejected only if the checker says no AND the answering model is less sure than this of it.
    check_own_floor: float = float(os.getenv("DUPLEX_CHECK_OWN_FLOOR", "0.9"))
    # Over Tamil passages the checker's "no" to a Tamil answer stands on its own. (The answering
    # model's confidence is asked for because the checker misreads Tamil answers against ENGLISH
    # passages. Same language it does not: of 162 answers about a Tamil novel its "no" was wrong
    # for 1 of 118 right ones and caught 22 of 44 wrong ones, the two-model rule 10.) 0 = as elsewhere.
    check_no_stands_ta: bool = os.getenv("DUPLEX_CHECK_NO_STANDS_TA", "1") == "1"
    # After a decline or a rejected answer, the passages the reranker rated next (only those it
    # still calls a match) are read once before the agent says it does not know: up to this
    # many. 0 = never. Measured in duplex/check.py, "the next passages".
    rag_more: int = int(os.getenv("DUPLEX_RAG_MORE", "3"))
    # A second reader (duplex/check.py): the checker answers the question itself while the answer is
    # being written, and the two are compared. Measured there: live, 35-36 of 39 unseen questions
    # right with it against 32 without, at about 0.2 s more before the first audio.
    # 0 = only the yes/no check on the written answer.
    second_reader: bool = os.getenv("DUPLEX_SECOND_READER", "1") == "1"
    # When the two readers differ, who is right is settled by further readings (ModelHub.settle).
    # 0 = by the answering model's confidence in each answer, as first built.
    reader_settle: bool = os.getenv("DUPLEX_READER_SETTLE", "1") == "1"
    second_reader_wait_s: float = float(os.getenv("DUPLEX_SECOND_READER_WAIT_S", "1.2"))   # then go on without it
    # The answering model sometimes says "not in my documents" for an answer that is there, mostly a
    # relation stated the other way round ("Murugaiyyan -- Poonkuzlali's brother", asked "Who is
    # Murugaiyyan's sister?"). If the second reader did find an answer, the passages are read three
    # more times and the answer is written out when the second reader gives it again and the
    # answering model, asked for a bare name, gives it too (ModelHub.after_decline). 0 = the
    # decline stands.
    decline_recheck: bool = os.getenv("DUPLEX_DECLINE_RECHECK", "1") == "1"
    # English questions over an English passage: three worked examples about a list of characters
    # go before the usual ones (ragprompt.CAST_EXAMPLES). 0 = the usual examples only. Off: on 442
    # English answers it gave 346 right and 3 wrong against 341 and 6, and on unstated questions
    # 8 wrong against 9, which is within what two runs of the same code differ by; and it did not
    # make the model answer the reversed relations itself (13 rechecks against 15).
    relation_examples: bool = os.getenv("DUPLEX_RELATION_EXAMPLES", "0") == "1"
    # Names in an answer are given the document's spelling before the answer is checked and
    # spoken (ModelHub.respell_answer). 0 = spoken as the model wrote them.
    respell_names: bool = os.getenv("DUPLEX_RESPELL_NAMES", "1") == "1"
    # An answer the check turns down is written once more before the agent declines. 0 = decline at once.
    second_attempt: bool = os.getenv("DUPLEX_SECOND_ATTEMPT", "1") == "1"
    max_upload_mb: int = int(os.getenv("DUPLEX_MAX_UPLOAD_MB", "20"))
    max_passages: int = int(os.getenv("DUPLEX_MAX_PASSAGES", "20000"))
    asr: str = os.getenv("DUPLEX_ASR", "whisper")            # whisper | nemotron
    asr_model: str = os.getenv("DUPLEX_ASR_MODEL", "openai/whisper-large-v3")
    # Tamil turns go to a Whisper fine-tuned on Tamil speech ("" = asr_model hears everything).
    # Measured (scripts/bench_asr.py, 120 real voices; scripts/asr_names_eval.py, 312 spoken names):
    #                              word errors   names heard   median time
    #   openai/whisper-large-v3       57.8 %       114/312       1535 ms
    #   vasista22/whisper-tamil-medium 29.8 %      242/312        867 ms
    #   vasista22/whisper-tamil-large-v2 30.4 %    234/312       1521 ms
    # Priming the fine-tune with the book's names (Whisper's prompt) made it worse: 196/312
    # with 8 names, 110/312 with 23. It was not trained with prompts.
    asr_model_ta: str = os.getenv("DUPLEX_ASR_MODEL_TA", "vasista22/whisper-tamil-medium")
    # The Tamil recogniser is told the names in the documents: a heard word that is a near
    # miss of one is corrected if the audio supports it (duplex/hearing.py). 242 -> 271 of
    # 312 spoken names heard, nothing changed in 120 news sentences. 0 = off.
    asr_names: bool = os.getenv("DUPLEX_ASR_NAMES", "1") == "1"
    nemotron_url: str = os.getenv("DUPLEX_NEMOTRON_URL", "http://127.0.0.1:8210/v1")
    nemotron_model: str = os.getenv(
        "DUPLEX_NEMOTRON_MODEL", "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4")
    # Voice: a Parler preset (jaya, kavitha, …) when the voice server is up, else "mms".
    voice: str = os.getenv("DUPLEX_VOICE", "jaya")
    parler_url: str = os.getenv("DUPLEX_PARLER_URL", "http://127.0.0.1:8220")
    tts_model: str = os.getenv("DUPLEX_TTS_MODEL", "facebook/mms-tts-tam")
    language: str = os.getenv("DUPLEX_LANG", "ta")
    history_turns: int = int(os.getenv("DUPLEX_HISTORY_TURNS", "8"))
    partial_every_ms: int = int(os.getenv("DUPLEX_PARTIAL_MS", "1200"))   # 0 disables live captions
    barge_min_ms: int = int(os.getenv("DUPLEX_BARGE_MIN_MS", "350"))
    barge_recheck_ms: int = int(os.getenv("DUPLEX_BARGE_RECHECK_MS", "400"))
    hold_ms: int = int(os.getenv("DUPLEX_HOLD_MS", "700"))
    # Speech resuming within this long of the endpoint continues the same turn.
    merge_window_ms: int = int(os.getenv("DUPLEX_MERGE_WINDOW_MS", "2000"))
    max_sessions: int = int(os.getenv("DUPLEX_MAX_SESSIONS", "6"))        # concurrent callers
    max_sentences: int = int(os.getenv("DUPLEX_MAX_SENTENCES", "4"))     # hard cap per spoken reply
