"""Questions about the Tamil book in the knowledge base (data/book_eval/ponniyin_selvan.json),
through the real search and prompt code on a temporary COPY of the knowledge base.

    .venv/bin/python scripts/book_eval.py                 is the passage that holds the answer among the 3 shown?
    .venv/bin/python scripts/book_eval.py --answers       …and is the spoken answer right (and declined where the book does not say)?
    .venv/bin/python scripts/book_eval.py --english       the first 30 questions asked in English as well
    .venv/bin/python scripts/book_eval.py --neighbours 1  with the passages either side shown too (DUPLEX_BOOK_NEIGHBOURS)
    .venv/bin/python scripts/book_eval.py --pdf FILE      add the book to the copy first, if the knowledge base does not have it
    .venv/bin/python scripts/book_eval.py --set unseen    the second set (45 + 5 questions), which no rule was tuned on

scripts/book_live.py asks the same questions of the live server, typed or spoken.

The questions were written from the book and each `gold` pattern set was checked to match
at least one passage. A passage counts only if it holds the patterns, so a passage that
answers in other words is counted as a miss: the passage score is a floor.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import time
from pathlib import Path

from _evalkit import ROOT, ask, declined, open_hub
from duplex.followup import Thread

FILES = {"seen": "ponniyin_selvan.json", "unseen": "ponniyin_selvan_unseen.json"}
SPEC: dict = {}


def holds(hit, gold: list[str]) -> bool:
    return hit.chunk.lang == "ta" and all(re.search(p, hit.chunk.text) for p in gold)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--english", action="store_true")
    ap.add_argument("--neighbours", type=int)
    ap.add_argument("--pdf")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--set", choices=sorted(FILES), default="seen")
    args = ap.parse_args()
    SPEC.update(json.loads((ROOT / "data" / "book_eval" / FILES[args.set]).read_text(encoding="utf-8")))
    hub, http, tmp = open_hub()
    book = SPEC["book"]
    if not any(c.doc.startswith(book) for c in hub.kb.chunks):
        if not args.pdf:
            print(f"{book} is not in the knowledge base; pass --pdf FILE to add it to the test copy")
            shutil.rmtree(tmp, ignore_errors=True)
            return
        made = await asyncio.to_thread(hub.kb.add_documents, Path(args.pdf), book)
        print(f"added to the copy: {sum(m['passages'] for m in made)} passages in {len(made)} documents")
    if args.neighbours is not None:
        hub.settings.book_neighbours = args.neighbours
    print(f"BOOK QUESTIONS [{len(hub.kb.chunks)} passages; neighbours shown: {hub.settings.book_neighbours}]")
    asked = [q for q in SPEC["questions"] if q["gold"]][: args.limit or None]
    cannot = [q for q in SPEC["questions"] if not q["gold"]]
    forms = [("ta", "ta", "accept")] + ([("en", "en", "accept_en")] if args.english else [])
    for lang, key, accept in forms:
        qs = [q for q in asked if q.get(key)]
        first = shown = right = said_no = 0
        took: list[float] = []
        for q in qs:
            t = time.perf_counter()
            if args.answers:
                text, hits, info = await ask(hub, http, lang, q[key], [], Thread())
            else:
                text, hits = "", await hub.retrieve(q[key], [], lang, Thread(), {})
            took.append(time.perf_counter() - t)
            found = [holds(h, q["gold"]) for h in hits]
            first += bool(found and found[0])
            shown += any(found)
            ok = any(x in text for x in q[accept]) and not declined(text, lang) if args.answers else any(found)
            right += ok
            said_no += bool(args.answers and declined(text, lang))
            if args.show or (args.answers and not ok):
                print(f"  {'OK  ' if ok else 'MISS'} {q['id']} {q[key]}\n        passage {'shown' if any(found) else 'not shown'}"
                      + (f" -> {text[:140]}" if args.answers else f" (top: {hits[0].chunk.heading[-30:] if hits else '-'})"))
        took.sort()
        print(f"  {lang}: passage with the answer first {first}/{len(qs)}, among those shown {shown}/{len(qs)}"
              + (f"; answer right {right}/{len(qs)}, declined {said_no}, wrong {len(qs) - right - said_no}" if args.answers else "")
              + f"; {1000 * took[len(took) // 2]:.0f} ms a question (median)")
    if args.answers:
        ok = 0
        for q in cannot:
            text, _, _ = await ask(hub, http, "ta", q["ta"], [], Thread())
            ok += declined(text, "ta")
            if not declined(text, "ta"):
                print(f"  MISS {q['id']} {q['ta']} -> {text[:140]}")
        print(f"  questions the book cannot answer: declined {ok}/{len(cannot)}")
        ok = 0
        for f in SPEC["followups"]:
            history, thread, text = [], Thread(), ""
            for turn in f["turns"]:
                text, _, _ = await ask(hub, http, "ta", turn, history, thread)
            good = any(x in text for x in f["accept"]) and not declined(text, "ta")
            ok += good
            if not good:
                print(f"  MISS {f['id']} {f['turns'][1]} -> {text[:140]}")
        print(f"  follow-up questions: {ok}/{len(SPEC['followups'])} right")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
