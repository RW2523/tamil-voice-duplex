"""The English copy as the APP makes it (duplex/twin.py, automatic name list), from the trial's work files:
   names.jsonl + wordkind.json + twin.jsonl (+ twin_auto.jsonl, the passages re-translated under the automatic list)
   -> auto_chunks.jsonl, auto_vectors.npy, auto_glossary.json, and work_auto/ (the app's work folder for this book)."""
import asyncio, json, os, shutil, sys
from dataclasses import asdict
from pathlib import Path
import httpx, numpy as np
ROOT = Path('/home/echomind/Desktop/tamil-voice-duplex'); HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from duplex import twin
from duplex.config import Settings
from duplex.rag import Chunk, Embedder
s = Settings()
source = [Chunk(**json.loads(l)) for l in open(ROOT / 'rag_store' / 'chunks.jsonl') if l.strip()]
source = [c for c in source if c.lang == 'ta' and c.doc.startswith('ponniyin-selvan.pdf')]
work = HERE / 'work_auto'; work.mkdir(exist_ok=True)
if not (work / 'names.jsonl').exists():
    shutil.copy(HERE / 'names.jsonl', work / 'names.jsonl')
    shutil.copy(HERE / 'wordkind.json', work / 'words.json')
    rows = {}
    for f in ('twin.jsonl', 'twin_auto.jsonl'):
        for l in open(HERE / f):
            r = json.loads(l); rows[r['id']] = r
    (work / 'twin.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows.values()) + '\n', encoding='utf-8')
async def main():
    last = [None]
    def progress(step, done=0, total=0):
        if step != last[0] or (total and done % 500 == 0): print(step, done, total, flush=True)
        last[0] = step
    async with httpx.AsyncClient(timeout=300) as http:
        model = twin.Model(http, s.check_url, s.check_model, json.loads(s.check_extra or '{}'))
        chunks, docs = await twin.make(source, work, model, progress)
    print(len(chunks), 'passages;', {d: len(e['names']) for d, e in docs.items()})
    (HERE / 'auto_chunks.jsonl').write_text('\n'.join(json.dumps(asdict(c), ensure_ascii=False) for c in chunks), encoding='utf-8')
    json.dump(docs, open(HERE / 'auto_glossary.json', 'w'), ensure_ascii=False, indent=0)
    v = Embedder(s.embed_model).docs([c.indexed for c in chunks]); np.save(HERE / 'auto_vectors.npy', v); print('vectors', v.shape)
asyncio.run(main())
