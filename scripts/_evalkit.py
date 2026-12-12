"""Shared by the offline tests: a model hub on a temporary COPY of the knowledge base
with the two test files added (the live index is never touched), and one function that
answers a question the way a session does.

Run any of the tests with DUPLEX_CHECK_URL= (empty) to see the numbers without the
second-opinion check on answers (duplex/check.py)."""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duplex.chunker import SentenceChunker                            # noqa: E402
from duplex.config import SCRIPT_GRAMMAR, Settings, llm_backends     # noqa: E402
from duplex.followup import Thread                                    # noqa: E402
from duplex.glossary import NameGlossary                              # noqa: E402
from duplex.models import ModelHub                                    # noqa: E402
from duplex.overview import Overviews                                 # noqa: E402
from duplex.rag import Embedder, KnowledgeBase, Reranker              # noqa: E402
from duplex.ragprompt import CUE, REFUSAL, ROMANISED_TAMIL as ROMANISED, bad_answer, build_messages, is_refusal, says_nothing, second_look, talk_messages  # noqa: E402,F401

declined = is_refusal


def open_hub() -> tuple[ModelHub, httpx.AsyncClient, Path]:
    s = Settings()
    tmp = Path(tempfile.mkdtemp(prefix="evalkit_"))
    shutil.copytree(s.rag_dir, tmp / "store")
    hub = ModelHub(s)
    hub.kb = KnowledgeBase(tmp / "store", Embedder(s.embed_model))
    hub.reranker = Reranker(s.rerank_model)
    hub.glossary = NameGlossary(tmp / "store")
    hub.about = Overviews(tmp / "store")
    for f in sorted((ROOT / "data" / "rag_eval").glob("*.txt")):
        hub.kb.add_file(f)
    http = httpx.AsyncClient(timeout=90)
    hub._http = http
    print(f"knowledge base copy: {len(hub.kb.chunks)} passages from {sorted({c.doc for c in hub.kb.chunks})}")
    return hub, http, tmp


async def ask(hub: ModelHub, http: httpx.AsyncClient, lang: str, question: str, history: list[dict],
              thread: Thread, context: str = "question", examples: bool = True):
    """One turn, as `VoiceSession` does it: search, prompt, answer. Appends the turn to
    `history` and updates `thread`. Returns (answer, passages, search info)."""
    if not getattr(hub, "_overviews_ready", False):          # the test files need their descriptions too
        await hub.ensure_overviews()
        hub._overviews_ready = True
    info: dict = {}
    hits = await hub.retrieve(question, history, lang, thread, info)
    b = llm_backends()[hub.settings.llm]
    asked = [m["content"] for m in history if m["role"] == "user"] + [question]

    def prompt(passages: list, hint: str = "") -> list[dict]:
        return build_messages(b, info.get("respelled") or question, passages, history, lang, info.get("translated", ""),
                              hub.shown_passages(passages, lang), info.get("standalone", ""), context, examples, info.get("follow"),
                              hint=hint, relations=hub.settings.relation_examples)

    async def write(msgs: list[dict]) -> str:
        for attempt in (0, 1):             # as the session does: one more try, with a cue, then the refusal line
            r = await http.post(f"{b.url}/chat/completions", json={
                "messages": msgs, "max_tokens": 160, "temperature": hub.settings.rag_temperature if attempt == 0 else 0.5,
                "grammar": SCRIPT_GRAMMAR[lang], **b.extra})
            text = r.json()["choices"][0]["message"]["content"].strip()
            if not bad_answer(text, bool(hits), lang, asked):
                return text
            info["retried"] = bad_answer(text, bool(hits), lang, asked)
            msgs = msgs[:-1] + [{**msgs[-1], "content": msgs[-1]["content"] + "\n" + CUE[lang]}]
        return REFUSAL[lang] if hits else text

    def opening(text: str) -> str:                           # the session checks the first sentence before speaking it
        chunker = SentenceChunker()
        return (chunker.push(text) + [chunker.flush() or ""])[0] or text

    def sentences(text: str) -> list[str]:
        chunker = SentenceChunker()
        parts = chunker.push(text)
        tail = chunker.flush()
        return (parts + ([tail] if tail else []))[: hub.settings.max_sentences]

    if hub.no_match(hits, question):                                   # small talk or not in the documents: no passages shown
        info["no_match"] = True
        text = await write(talk_messages(b, question, lang))
        thread.last_doc = ""
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
        return text, hits, info
    reading = hub.start_reading(question, info, hits, lang)     # the second reader, alongside the writing
    spell = lambda t: hub.respell_answer(t, info, hits, question, lang)   # noqa: E731  (the session does it sentence by sentence)
    text = spell(await write(prompt(hits)))
    refused: list[str] = []
    around = ""                                              # the second reading, once an answer is written around it
    for attempt in (0, 1):                                   # a rejected answer is written once more
        first = opening(text)
        if hits and attempt == 0 and is_refusal(first, lang):
            # a decline, though the second reader may have the answer (ModelHub.after_decline)
            around = await hub.after_decline(question, info, hits, lang, reading)
            if around:
                info["second_attempt"] = "second reading"
                info.setdefault("rejected_answer", text)
                text = spell(await write(prompt(second_look(hits), hub.hint_for(around, hits, lang))))
                continue
        if not hits or is_refusal(first, lang):
            break
        cut = hub.name_alone(first, around, question, info, lang) if around else first    # written around a bare name
        checked = None
        if cut != first and str(info.get("readers", "")).startswith("declined"):         # there, checked as it was written
            checked = await hub.matches_reading(question, info, hits, lang, first, around)
        if cut != first and checked is not False:
            first = text = cut
        if checked is not None:
            verdict = checked
        elif first.strip() in refused or says_nothing(question, first):
            verdict = False
        elif around:
            verdict = await hub.matches_reading(question, info, hits, lang, first, around)
        else:
            verdict, around = await hub.first_verdict(question, info, hits, lang, first, reading)
        if verdict is False and info.get("readers") == "differ":      # settle who is right (ModelHub.settle)
            decision, around = await hub.settle(question, info, hits, lang)
            if decision == "keep":
                verdict, text = True, first              # live, only the first sentence of a kept answer is spoken
        if verdict is not None:
            info["checked"] = "supported" if verdict else "rejected"
        if verdict is not False:
            break
        refused.append(first.strip())
        info.setdefault("rejected_answer", text)
        if attempt == 0 and around:
            info["second_attempt"] = "second reading"
            text = spell(await write(prompt(second_look(hits), hub.hint_for(around, hits, lang))))
        elif attempt == 0 and hub.settings.second_attempt and info.get("readers") in (None, "", "agree"):
            info["second_attempt"] = True
            text = spell(await write(prompt(second_look(hits))))
        else:
            text = REFUSAL[lang]
            break
    if reading is not None and not reading.done():
        reading.cancel()
    more = info.get("more") or []
    if more and hits and is_refusal(opening(text), lang):
        # One more look, at the passages the reranker rated next (Settings.rag_more), as the session does.
        info["strict"] = info["more_tried"] = True
        again = hub.respell_answer(await write(prompt(more)), info, more, question, lang)
        first = opening(again)
        if not is_refusal(first, lang) and not says_nothing(question, first) and \
                await hub.answer_supported(question, info, more, lang, first) is not False:
            text, hits, around = again, more, ""
            info["checked"] = "supported"
    if hits and is_refusal(opening(text), lang):             # a decline is the whole answer: nothing after it is spoken
        text = REFUSAL[lang] if around else opening(text)
    parts = sentences(text) if hits and not is_refusal(text, lang) else []
    if len(parts) > 1 or (parts and len(parts) < len(sentences(text))):
        kept = parts[:1]                                     # the session speaks sentence by sentence and
        for later in parts[1:]:                              # stops before one the check turns down
            if hub.settings.check_every_sentence and not is_refusal(later, lang) and \
                    await hub.answer_supported(question, info, hits, lang, later, " ".join(kept)) is False:
                info["trimmed"] = " ".join(parts[len(kept):])
                break
            kept.append(later)
        text = " ".join(kept)
    thread.last_doc = "" if declined(text, lang) or not hits else hits[0].chunk.doc
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    return text, hits, info
