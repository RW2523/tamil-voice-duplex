"""Every book question through the real pipeline on a temporary COPY of the index with the machine-made
English twin of the Tamil book added. run.py OUT RUNS SPEC VARIANT   (VARIANT: twin = without the published
English file, twin+eng = with it)."""
import asyncio, json, os, re, shutil, sys, time
import numpy as np
sys.path.insert(0, "/home/echomind/Desktop/tamil-voice-duplex/scripts")
from _evalkit import ROOT, ask, declined, open_hub
from duplex.followup import Thread
from duplex.rag import Chunk, KeywordIndex
HERE = os.path.dirname(os.path.abspath(__file__))
out, runs, spec, variant = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
SPEC = json.loads((ROOT / "data" / "book_eval" / spec).read_text(encoding="utf-8"))
async def main():
    hub, http, tmp = open_hub()
    if variant in ("twin", "names"):
        print("removed from the COPY:", hub.kb.delete_named("pm1013.pdf", save=False), hub.glossary.remove("pm1013.pdf"), hub.about.remove("pm1013.pdf"), flush=True)
    new = [Chunk(**json.loads(l)) for l in open(HERE + "/twin_chunks.jsonl") if l.strip()]
    vecs = np.load(HERE + "/twin_vectors.npy")
    if variant == "names":                    # the twin's name list without its passages
        new, vecs = [], vecs[:0]
    assert len(new) == len(vecs) and vecs.shape[1] == hub.kb.vectors.shape[1]
    with hub.kb._lock:
        hub.kb.chunks.extend(new)
        hub.kb.vectors = np.vstack([hub.kb.vectors, vecs])
        hub.kb.keywords = KeywordIndex([c.indexed for c in hub.kb.chunks])
    for doc, names in json.load(open(HERE + "/twin_glossary.json")).items():
        hub.glossary.put(doc, title="Ponniyin Selvan", status="ready", names=names)
    src = json.load(open(HERE + "/twin_src.json"))
    print("copy now holds", len(hub.kb.chunks), "passages;", len(new), "of them the twin;", len(hub.all_names()), "names", flush=True)
    rows = []
    for run in range(runs):
        for q in SPEC["questions"]:
            t = time.perf_counter()
            text, hits, info = await ask(hub, http, "ta", q["ta"], [], Thread())
            gold = q["gold"]
            is_gold = lambda c: bool(gold) and c.lang == "ta" and all(re.search(p, c.text) for p in gold)
            gold_ids = {c.id for c in hub.kb.chunks if is_gold(c)} if gold else set()
            found = [is_gold(h.chunk) or src.get(h.chunk.id.split("#")[0]) in gold_ids for h in hits]
            dec = declined(text, "ta")
            ok = dec if not gold else (any(x in text for x in q["accept"]) and not dec)
            block, asked = info.get("check_inputs", ("", ""))
            rows.append({"run": run, "id": q["id"], "q": q["ta"], "answerable": bool(gold), "accept": q.get("accept"), "text": text, "ok": ok,
                         "declined": dec, "found": found, "s": round(time.perf_counter() - t, 2),
                         "hits": [{"id": h.chunk.id, "doc": h.chunk.doc, "lang": h.chunk.lang, "heading": h.chunk.heading, "text": h.chunk.text, "score": round(h.score, 3),
                                   "twin": h.chunk.id.split("#")[0] in src} for h in hits],
                         "block": block, "asked": asked,
                         "info": {k: v for k, v in info.items() if k not in ("check_inputs",) and isinstance(v, (str, int, float, bool, list, dict, tuple, type(None)))}})
            print(run, q["id"], "OK " if ok else "MISS", text[:90], flush=True)
        json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1, default=str)
    a = [r for r in rows if r["answerable"]]; u = [r for r in rows if not r["answerable"]]
    print("answerable: right", sum(r["ok"] for r in a), "declined", sum(r["declined"] for r in a), "wrong", sum(not r["ok"] and not r["declined"] for r in a), "of", len(a),
          "| unanswerable declined", sum(r["declined"] for r in u), "of", len(u), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
asyncio.run(main())
