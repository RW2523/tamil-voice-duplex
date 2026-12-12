"""The Tamil book's passages through Qwen (:8355), several at once, resumable.
   job.py names      -> names.jsonl     (the names each passage lists)
   job.py translate  -> twin.jsonl      (needs lexicon.json: the names to hold fixed)
Slows to 2 at a time while anyone is talking to the live bot."""
import asyncio, json, os, re, sys, time, httpx
from twin import QWEN, NAMES_SYS, TR_SYS, TA, call, stem
from english import english, stems
ROOT='/home/echomind/Desktop/tamil-voice-duplex'
HERE=os.path.dirname(os.path.abspath(__file__))
rows=[json.loads(l) for l in open(ROOT+'/rag_store/chunks.jsonl')]
ta=[r for r in rows if r['lang']=='ta' and r['doc'].startswith('ponniyin-selvan.pdf')]
mode=sys.argv[1]; out=os.path.join(HERE,{'names':'names.jsonl','translate':'twin_auto.jsonl'}[mode])
done={json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
AFF=set(json.load(open(os.path.join(HERE,'affected.json')))); todo=[r for r in ta if r['id'] not in done and r['id'] in AFF]
limit=int(sys.argv[2]) if len(sys.argv)>2 else None
if limit: todo=todo[:limit]
allowed=8
if mode=='translate':
    LEX=json.load(open(os.path.join(HERE,'lexicon_auto.json')))          # [tamil name, ...], longest first
    T='[\u0B80-\u0BFF]'
    PAT={n:re.compile('(?<!'+T+')'+(T+'*\\s+').join(re.escape(w) for w in stems(n))) for n in LEX}
    def present(text):
        return [n for n in LEX if PAT[n].search(text)][:20]        # most often listed first
async def names(http,r):
    raw=await call(http,QWEN,NAMES_SYS,r['text'],150)
    got=[]
    for line in raw.splitlines():
        n=re.sub(r'\s+',' ',re.sub(r'^[\s\-•*\d.)]+','',line).strip(' .,:;')).strip()
        if not n or len(n)<3 or len(n)>40 or n in got or re.search(r'[A-Za-z]',n) or not TA.search(n): continue
        if all(stem(w) in r['text'] for w in n.split()): got.append(n)
    return {"id":r['id'],"names":got[:16]}
async def translate(http,r):
    ns=present(r['text'])
    user=("Names (spell them exactly like this):\n"+"\n".join(f"{n} = {english(n)}" for n in ns)+"\n\n" if ns else "")+"Passage:\n"+r['text']
    en=await call(http,QWEN,TR_SYS,user,1000)
    return {"id":r['id'],"names":ns,"en":re.sub(r'^(Translation|English|Passage)\s*:\s*','',en).strip()}
async def main():
    global allowed
    q=asyncio.Queue()
    for r in todo: q.put_nowait(r)
    f=open(out,'a'); n=0; t0=time.time(); fails=0
    async with httpx.AsyncClient(timeout=300) as http:
        async def gate():
            global allowed
            while True:
                try: s=(await http.get('http://127.0.0.1:8200/api/health',timeout=5)).json().get('sessions',0)
                except Exception: s=0
                allowed=2 if s else 8
                await asyncio.sleep(15)
        async def worker(i):
            nonlocal n,fails
            while not q.empty():
                if i>=allowed: await asyncio.sleep(5); continue
                r=q.get_nowait()
                for attempt in range(4):
                    try:
                        o=await (names if mode=='names' else translate)(http,r); break
                    except Exception as e:
                        o=None; fails+=1; await asyncio.sleep(5*(attempt+1))
                if o is None: print('gave up',r['id'],flush=True); continue
                f.write(json.dumps(o,ensure_ascii=False)+'\n'); f.flush(); n+=1
                if n%200==0: print(f"{n}/{len(todo)} {time.time()-t0:.0f}s fails={fails} allowed={allowed}",flush=True)
        g=asyncio.create_task(gate())
        await asyncio.gather(*[worker(i) for i in range(8)])
        g.cancel()
    print(f"done {n} of {len(todo)} in {time.time()-t0:.0f}s, fails={fails}",flush=True)
asyncio.run(main())
