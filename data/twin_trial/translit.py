"""Tamil name -> one fixed, readable English spelling (rule-based, so always the same)."""
import re
V={'அ':'a','ஆ':'a','இ':'i','ஈ':'i','உ':'u','ஊ':'u','எ':'e','ஏ':'e','ஐ':'ai','ஒ':'o','ஓ':'o','ஔ':'au'}
S={'ா':'a','ி':'i','ீ':'i','ு':'u','ூ':'u','ெ':'e','ே':'e','ை':'ai','ொ':'o','ோ':'o','ௌ':'au'}
C={'க':'k','ங':'n','ச':'s','ஞ':'n','ட':'t','ண':'n','த':'th','ந':'n','ப':'p','ம':'m','ய':'y','ர':'r','ல':'l','வ':'v',
   'ழ':'zh','ள':'l','ற':'r','ன':'n','ஜ':'j','ஷ':'sh','ஸ':'s','ஹ':'h'}
SOFT={'க':'g','ச':'s','ட':'d','த':'th','ப':'b'}          # a single stop between vowels
NASAL={'க':'g','ச':'j','ட':'d','த':'d','ப':'b','ற':'dr'}   # after its nasal: ng, nj, nd, nd, mb, ndr
PULLI='்'
def word(w:str)->str:
    units=[]                                   # (consonant or '', vowel or None)
    i=0
    while i<len(w):
        ch=w[i]
        if ch in V: units.append(('',V[ch])); i+=1
        elif ch in C:
            nxt=w[i+1] if i+1<len(w) else ''
            if nxt==PULLI: units.append((ch,None)); i+=2
            elif nxt in S: units.append((ch,S[nxt])); i+=2
            else: units.append((ch,'a')); i+=1
        else: i+=1
    out=[]
    for k,(c,v) in enumerate(units):
        if not c: out.append(v); continue
        prev=units[k-1] if k else None
        after_pulli=prev is not None and prev[1] is None
        if c in SOFT or c=='ற':
            if after_pulli and prev[0]==c:      # second of a doubled stop: kk, ch, tt, th, pp, tr
                first,s={'க':('k','k'),'ச':('c','h'),'ட':('t','t'),'த':('','th'),'ப':('p','p'),'ற':('t','r')}[c]
                out[-1]=first
            elif after_pulli and prev[0] in 'ஙஞணநமன' and c in NASAL: s=NASAL[c]
            elif c=='ற': s='r'
            elif v is None or prev is None or after_pulli: s=C[c]
            else: s=SOFT[c]
        else: s=C[c]
        out.append(s+(v or ''))
    r=''.join(out)
    return r[:1].upper()+r[1:]
def name(n:str)->str:
    return ' '.join(word(p) for p in re.split(r'[\s\-]+',n.strip()) if p)
if __name__=='__main__':
    for n in 'வந்தியத்தேவன் கந்தமாறன் பழுவேட்டரையர் நந்தினி குந்தவை பழையாறை அருள்மொழிவர்மர் ஆழ்வார்க்கடியான் பூங்குழலி செம்பியன் மாதேவி கண்டராதித்தர் சுந்தர சோழர் கோடிக்கரை மதுராந்தகன் ஆதித்த கரிகாலன் வானதி தஞ்சை காஞ்சி ரவிதாஸன் பார்த்திபேந்திரன் மந்தாகினி சேந்தன் அமுதன் கொள்ளிடம் இராஜாதித்தர் திருமலையப்பன் பொன்னியின் செல்வன் கடம்பூர் அநிருத்தர் மணிமேகலை'.split(): print(n, name(n), end=' | ')
