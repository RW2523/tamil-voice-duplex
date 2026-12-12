"""Two steps per Tamil passage: list its names, then translate with those names' spellings fixed."""
import re, time
from translit import name as spell
SARVAM=('http://127.0.0.1:8201/v1','default',{"chat_template_kwargs":{"enable_thinking":False}})
QWEN=('http://127.0.0.1:8355/v1','nvidia/Qwen3-30B-A3B-FP4',{"stop_token_ids":[151645,151643],"chat_template_kwargs":{"enable_thinking":False}})
NAMES_SYS=("From the Tamil passage, list the proper names: specific people, places, rivers, kingdoms, dynasties and temples. "
           "Write each in Tamil exactly as a name, without case endings (கந்தமாறனுடைய -> கந்தமாறன், பழையாறைக்கு -> பழையாறை), one per line. "
           "Do not list ordinary words or bare titles (இளவரசர், சக்கரவர்த்தி, சேநாதிபதி, அரசர், ராணி). If there are none, reply with a single dash.")
TR_SYS=("You translate passages of a Tamil historical novel into plain modern English, sentence by sentence. "
        "Translate every sentence faithfully; do not summarise, explain, or add anything. "
        "Spell each listed name exactly as given in the list. Reply with the English translation only.")
GRAMMAR='root ::= line ("\\n" line)*\nline ::= "-" | [\\u0B80-\\u0BFF] [\\u0B80-\\u0BFF \\-]*'
TA=re.compile(r'[஀-௿]')
async def call(http,backend,system,user,max_tokens,grammar=None):
    url,model,extra=backend
    body={"model":model,"messages":[{"role":"system","content":system},{"role":"user","content":user}],"max_tokens":max_tokens,"temperature":0.0,**extra}
    if grammar: body["grammar"]=grammar
    r=await http.post(url+'/chat/completions',json=body)
    return r.json()['choices'][0]['message']['content'].strip()
def stem(n): return n[:-1] if n.endswith('்') else n
async def names_in(http,backend,text):
    raw=await call(http,backend,NAMES_SYS,text,120,GRAMMAR if backend is SARVAM else None)
    out=[]
    for line in raw.splitlines():
        n=re.sub(r'\s+',' ',line.strip(' -•.,')).strip()
        if not n or not TA.search(n) or len(n)<3 or len(n)>40 or n in out: continue
        if all(stem(w) in text for w in n.split()): out.append(n)      # every word of it stands in the passage
    return out[:14]
async def translate(http,backend,text,names):
    user=("Names (spell them exactly like this):\n"+"\n".join(f"{n} = {spell(n)}" for n in names)+"\n\n" if names else "")+"Passage:\n"+text
    out=await call(http,backend,TR_SYS,user,900)
    return re.sub(r'^(Translation|English|Passage)\s*:\s*','',out).strip()
async def twin(http,text,backend=SARVAM,name_backend=SARVAM):
    t=time.perf_counter()
    names=await names_in(http,name_backend,text)
    en=await translate(http,backend,text,names)
    return {"names":names,"en":en,"s":round(time.perf_counter()-t,2)}
