"""Feasibility test for the knowledge base, on data/rag_eval/.

  retrieval   for each embedding model: is the right passage ranked 1st / in the top 3,
              for Tamil questions against a Tamil file and against an English file?
  answers     for each LLM: given the top-3 passages, is the spoken answer right, and
              does it decline when the files do not contain the answer?

    .venv/bin/python scripts/rag_eval.py retrieval [model ...]
    .venv/bin/python scripts/rag_eval.py answers   [llm ...]
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duplex.rag import Embedder, KnowledgeBase       # noqa: E402

EVAL = ROOT / "data" / "rag_eval"
SPEC = json.loads((EVAL / "questions.json").read_text())
QS = SPEC["questions"]
DOCS = sorted(p for p in EVAL.glob("*.txt"))


def build(model_id: str) -> KnowledgeBase:
    kb = KnowledgeBase(Path(tempfile.mkdtemp(prefix="rag_eval_")), Embedder(model_id))
    for d in DOCS:
        kb.add_file(d)
    return kb


def retrieval(models: list[str]) -> None:
    out = {}
    for mid in models:
        t0 = time.perf_counter()
        kb = build(mid)
        built = time.perf_counter() - t0
        res = {"ta": {"n": 0, "v1": 0, "v3": 0, "h1": 0, "h3": 0}, "en": {"n": 0, "v1": 0, "v3": 0, "h1": 0, "h3": 0}}
        top_in, top_out, lat, misses = [], [], [], []
        for q in QS:
            t = time.perf_counter()
            hits = kb.search(q["q"], k=3)
            lat.append(time.perf_counter() - t)
            cos = kb.vectors @ kb.embedder.query(q["q"])
            if q["doc"] is None:
                top_out.append(float(cos.max()))
                continue
            top_in.append(float(cos.max()))
            lang = "ta" if q["doc"].endswith("_ta.txt") else "en"
            gold = [i for i, c in enumerate(kb.chunks) if c.doc == q["doc"] and c.heading == q["gold"]]
            vrank = list(np.argsort(-cos))
            r = res[lang]
            r["n"] += 1
            r["v1"] += vrank[0] in gold
            r["v3"] += any(i in gold for i in vrank[:3])
            r["h1"] += bool(hits) and hits[0].chunk.heading == q["gold"] and hits[0].chunk.doc == q["doc"]
            h3 = any(h.chunk.heading == q["gold"] and h.chunk.doc == q["doc"] for h in hits)
            r["h3"] += h3
            if not h3:
                misses.append(q["id"])
        lat.sort()
        out[mid] = {"passages": len(kb.chunks), "build_s": round(built, 1), "search_ms": round(1000 * lat[len(lat) // 2], 1),
                    "tamil_file": res["ta"], "english_file": res["en"], "misses_hybrid_top3": misses,
                    "top_cosine_answerable": [round(min(top_in), 3), round(sum(top_in) / len(top_in), 3)],
                    "top_cosine_unanswerable": [round(x, 3) for x in top_out]}
        print(json.dumps({mid: out[mid]}, ensure_ascii=False), flush=True)
        shutil.rmtree(kb.root, ignore_errors=True)
        del kb
    (ROOT / "reports" / "rag-retrieval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


async def answers(llms: list[str], embed_model: str) -> None:
    from duplex.config import llm_backends
    from duplex.models import StreamingLLM
    from duplex.ragprompt import build_messages
    kb = build(embed_model)
    out = {}
    for name in llms:
        llm = StreamingLLM(llm_backends()[name])
        if not await llm.available():
            print(f"-- {name} not running")
            continue
        rows, ok = [], {"ta": 0, "en": 0, "no": 0}
        for q in QS:
            hits = kb.search(q["q"], k=3)
            t0, first, text = time.perf_counter(), None, ""
            async for piece in llm.stream(build_messages(llm.backend, q["q"], hits, [], "ta"), 0.15, "ta"):
                first = first or time.perf_counter() - t0
                text += piece
            text = text.strip()
            kind = "no" if q["doc"] is None else ("ta" if q["doc"].endswith("_ta.txt") else "en")
            good = (SPEC["refusal_marker"] in text) if kind == "no" else any(a in text for a in q["accept"])
            ok[kind] += good
            rows.append({"id": q["id"], "ok": good, "ttft_ms": round(1000 * (first or 0)), "answer": text})
            print(f"[{name}] {q['id']} {'OK  ' if good else 'MISS'} {round(1000 * (first or 0)):4d} ms  {text[:150]!r}", flush=True)
        await llm.aclose()
        ttft = sorted(r["ttft_ms"] for r in rows)
        out[name] = {"tamil_file": f"{ok['ta']}/10", "english_file": f"{ok['en']}/10", "declined_when_absent": f"{ok['no']}/3",
                     "median_first_token_ms": ttft[len(ttft) // 2], "rows": rows}
        print(json.dumps({name: {k: v for k, v in out[name].items() if k != "rows"}}, ensure_ascii=False), flush=True)
    (ROOT / "reports" / "rag-answers.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "retrieval":
        retrieval(rest or ["Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-m3"])
    else:
        embed = next((a.split("=", 1)[1] for a in rest if a.startswith("--embed=")), "Qwen/Qwen3-Embedding-0.6B")
        asyncio.run(answers([a for a in rest if not a.startswith("--")] or ["sarvam-30b", "agaram-2.5b"], embed))
