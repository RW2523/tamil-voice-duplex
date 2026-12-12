"""twin.jsonl + heads.json -> twin_chunks.jsonl, twin_vectors.npy, twin_glossary.json, twin_src.json (and bad.json: passages left out)."""
import hashlib, json, os, re, sys
import numpy as np
ROOT='/home/echomind/Desktop/tamil-voice-duplex'; HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,ROOT)
from english import english
PARTS={'முதல் பாகம் - புது வெள்ளம்':'Part 1 - New Floods','இரண்டாம் பாகம் - சுழற்காற்று':'Part 2 - Whirlwind','மூன்றாம் பாகம் - கொலை வாள்':'Part 3 - The Killer Sword',
       'நான்காம் பாகம் - மணிமகுடம்':'Part 4 - The Jewelled Crown','ஐந்தாம் பாகம் - தியாக சிகரம்':'Part 5 - The Pinnacle of Sacrifice'}
TA_RUN=re.compile(r'[஀-௿]+(?:[ \-][஀-௿]+)*')
rows=[json.loads(l) for l in open(ROOT+'/rag_store/chunks.jsonl')]
ta=[r for r in rows if r['lang']=='ta' and r['doc'].startswith('ponniyin-selvan.pdf')]
tw={}
for l in open(HERE+'/twin.jsonl'):
    o=json.loads(l); tw[o['id']]=o
heads=json.load(open(HERE+'/heads.json'))
chunks=[]; src={}; gloss={}; bad=[]
for r in ta:
    t=tw.get(r['id'])
    if not t: bad.append((r['id'],'missing')); continue
    en=t['en'].strip()
    share=len(re.findall(r'[஀-௿]',en))/max(1,len(en))
    if share>0.2: bad.append((r['id'],'left in Tamil')); continue
    if len(en)<0.35*len(r['text']): bad.append((r['id'],'too short')); continue
    if len(en)>4*len(r['text']): bad.append((r['id'],'too long')); continue
    en=TA_RUN.sub(lambda m: english(m.group(0)),en).replace(' -- ',' — ')
    doc=f"ponniyin-selvan.pdf · {PARTS[r['doc'].split(' · ')[1]]} (English)"
    c={"id":'t'+r['id'][:11],"doc_id":'tw'+hashlib.md5(doc.encode()).hexdigest()[:8],"doc":doc,"lang":"en","heading":heads[r['heading']],"text":en,"seq":r['seq'],"page":r['page']}
    chunks.append(c); src[c['id']]=r['id']
    g=gloss.setdefault(doc,{})
    for n in t.get('names',[]):
        e=english(n)
        if re.search(r'\b'+re.escape(e)+r'\b',en): g[e]=n
print(len(chunks),'twin passages;',len(bad),'left out',{k:sum(1 for _,b in bad if b==k) for k in {b for _,b in bad}})
print({d:len(g) for d,g in gloss.items()})
json.dump(bad,open(HERE+'/bad.json','w')); json.dump(src,open(HERE+'/twin_src.json','w')); json.dump(gloss,open(HERE+'/twin_glossary.json','w'),ensure_ascii=False,indent=0)
open(HERE+'/twin_chunks.jsonl','w').write('\n'.join(json.dumps(c,ensure_ascii=False) for c in chunks))
if '--no-embed' not in sys.argv:
    from duplex.config import Settings
    from duplex.rag import Embedder
    v=Embedder(Settings().embed_model).docs([f"{c['heading']}. {c['text']}" for c in chunks])
    np.save(HERE+'/twin_vectors.npy',v); print('vectors',v.shape)
