"""names.jsonl -> lexicon.json (names to hold fixed, most listed first) and words.json (English for the ordinary words inside them).
Each word of a listed name is put to Qwen once: a name, or an ordinary word (then its English meaning)."""
import asyncio, collections, json, os, re, sys, httpx
from twin import QWEN, call
import english as E
HERE=os.path.dirname(os.path.abspath(__file__)); MIN=int(sys.argv[1]) if len(sys.argv)>1 else 3
c=collections.Counter()
for l in open(HERE+'/names.jsonl'):
    for n in set(json.loads(l)['names']): c[' '.join(E.words(n))]+=1
def variant(n):                     # a case form or a form of address of a name that is listed itself
    if n+'்' in c: return True
    if n.endswith('ா') and any(n[:-1]+e in c for e in ('ன்','ர்','ள்','')): return True
    return False
cand=[n for n,k in c.items() if k>=MIN and not variant(n) and not re.search(r'\d',n) and len(n.split())<=3]
wordset=sorted({w for n in cand for w in n.split() if w not in E.WORDS and not any(w.rstrip('்')==k or w.startswith(k) for k in E.KNOWN)})
SYS=("Write the given Tamil word in English. If it is an ordinary word, translate it. If it is the name of a person, place, river, clan or god, "
     "write the name in English letters. Reply with the English only, one to three words.")
import difflib
sys.path.insert(0,'/home/echomind/Desktop/tamil-voice-duplex')
from duplex.glossary import sound
from translit import word as spell
STOP=set(open(HERE+'/stop.txt',encoding='utf-8').read().split('\n')) if os.path.exists(HERE+'/stop.txt') else set()
KEEP=set(open(HERE+'/keep.txt',encoding='utf-8').read().split('\n')) if os.path.exists(HERE+'/keep.txt') else set()
def respelt(w,reply):          # the model wrote the word out in English letters instead of translating it: a name
    return difflib.SequenceMatcher(None,sound(reply.replace(' ','')),sound(spell(w))).ratio()>=0.6
async def main():
    cache=json.load(open(HERE+'/wordkind.json')) if os.path.exists(HERE+'/wordkind.json') else {}
    todo=[w for w in wordset if w not in cache]; sem=asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=120) as http:
        async def one(w):
            async with sem:
                try: cache[w]=(await call(http,QWEN,SYS,w,12)).splitlines()[0].strip(' ."')
                except Exception as e: print('fail',w,e)
        await asyncio.gather(*[one(w) for w in todo])
    json.dump(cache,open(HERE+'/wordkind.json','w'),ensure_ascii=False,indent=0)
    known=lambda w: any(w.rstrip('்')==k or w.startswith(k) for k in E.KNOWN)
    isname=lambda w: w not in E.WORDS and w not in STOP and (known(w) or w in KEEP or respelt(w,cache.get(w,'')))
    keep=[n for n in cand if n not in STOP and any(isname(w) for w in n.split())]
    keep.sort(key=lambda n:-c[n])
    json.dump(keep,open(HERE+'/lexicon.json','w'),ensure_ascii=False)
    json.dump({n:c[n] for n in keep},open(HERE+'/lexcount.json','w'),ensure_ascii=False)
    print(len(c),'distinct listed;',len(cand),'listed',MIN,'+ times;',len(keep),'kept as names;',len(wordset),'words judged,',sum(1 for w in wordset if not isname(w)),'ordinary')
    print('DROPPED:',' | '.join(f"{n}={'/'.join(cache.get(w,'?') for w in n.split())}" for n in sorted(cand,key=lambda n:-c[n]) if n not in keep)[:3000])
    print('KEPT:',' | '.join(f"{n}={E.english(n)}" for n in keep[:int(sys.argv[2]) if len(sys.argv)>2 else 150]))
asyncio.run(main())
