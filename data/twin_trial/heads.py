"""English chapter headings for the twin (one call per chapter title) -> heads.json {tamil heading: english heading}."""
import asyncio, json, os, re, httpx
from twin import QWEN, call
from english import english, stems
ROOT='/home/echomind/Desktop/tamil-voice-duplex'; HERE=os.path.dirname(os.path.abspath(__file__))
PARTS={'முதல் பாகம் - புது வெள்ளம்':'Part 1 - New Floods','இரண்டாம் பாகம் - சுழற்காற்று':'Part 2 - Whirlwind','மூன்றாம் பாகம் - கொலை வாள்':'Part 3 - The Killer Sword',
       'நான்காம் பாகம் - மணிமகுடம்':'Part 4 - The Jewelled Crown','ஐந்தாம் பாகம் - தியாக சிகரம்':'Part 5 - The Pinnacle of Sacrifice'}
rows=[json.loads(l) for l in open(ROOT+'/rag_store/chunks.jsonl')]
hs=list(dict.fromkeys(r['heading'] for r in rows if r['lang']=='ta' and r['doc'].startswith('ponniyin-selvan.pdf')))
LEX=json.load(open(HERE+'/lexicon.json'))
SYS="Translate this chapter title of a Tamil historical novel into English. Spell each listed name exactly as given. Reply with the English title only."
async def main():
    sem=asyncio.Semaphore(8); out={}
    async with httpx.AsyncClient(timeout=120) as http:
        async def one(h):
            part,_,rest=h.partition(' · ')
            m=re.fullmatch(r'அத்தியாயம் (\d+) - (.+)',rest)
            if not m: out[h]=f"{PARTS[part]} · "+('Contents' if 'பொருளடக்கம்' in rest else rest); return
            ns=[n for n in LEX if all(re.search(r'(?<![஀-௿])'+re.escape(s),m.group(2)) for s in stems(n))][:5]
            user=("Names:\n"+"\n".join(f"{n} = {english(n)}" for n in ns)+"\n\n" if ns else "")+"Title: "+m.group(2)
            async with sem: t=await call(http,QWEN,SYS,user,40)
            t=re.sub(r'^(Title|English)\s*:\s*','',t.splitlines()[0]).strip(' "“”')
            out[h]=f"{PARTS[part]} · Chapter {m.group(1)} - {t}"
        await asyncio.gather(*[one(h) for h in hs])
    json.dump(out,open(HERE+'/heads.json','w'),ensure_ascii=False,indent=0)
    for h in hs[:6]+hs[150:154]: print(h,'=>',out[h])
    print(len(out))
asyncio.run(main())
