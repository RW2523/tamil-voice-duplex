"""The English spelling used for a Tamil name everywhere in the twin."""
import re
from translit import word as spell_word
KNOWN={'சோழ':'Chola','பாண்டிய':'Pandya','பல்லவ':'Pallava','இலங்கை':'Lanka','ஈழ':'Eelam','சிவபெருமான':'Lord Shiva','சிவன':'Shiva',
       'திருமால':'Vishnu','இராமர':'Rama','ராமர':'Rama','அயோத்தி':'Ayodhya','மதுரை':'Madurai','தஞ்சாவூர':'Thanjavur','காஞ்சி':'Kanchi',
       'காவேரி':'Kaveri','காவிரி':'Kaveri','பொன்னி':'Ponni','இமயமலை':'Himalaya','கங்கை':'Ganga','பிரம்மா':'Brahma','இந்திரன':'Indra','யமன':'Yama','துர்க்கை':'Durga'}
WORDS={'ஏரி':'Lake','கோயில்':'Temple','ஆலயம்':'Temple','நதி':'River','ஆறு':'River','மகாராஜா':'Maharaja','சக்கரவர்த்தி':'Emperor','ராஜ்யம்':'Kingdom',
       'சாம்ராஜ்யம்':'Empire','நாடு':'Country','பெரிய':'Elder','சின்ன':'Younger','இளைய':'Younger','கோட்டை':'Fort','நகர்':'City','நகரம்':'City',
       'மலை':'Hill','தீவு':'Island','இளவரசர்':'Prince','இளவரசி':'Princess','ராணி':'Queen','மன்னர்':'King','அரசர்':'King','தாய்':'Mother',
       'குலம்':'Clan','வம்சம்':'Dynasty','துறைமுகம்':'Port','கடல்':'Sea','மாளிகை':'Palace','அரண்மனை':'Palace','மடம்':'Monastery','மன்னர்கள்':'Kings','மன்னன்':'King','சோதிடர்':'Astrologer','ஜோதிடர்':'Astrologer','ஜோசியர்':'Astrologer','பேரரசு':'Empire',
       'இளையராணி':'Young Queen','இளையபிராட்டி':'Young Princess','தளபதி':'Commander','தனாதிகாரி':'Treasurer','மண்டலம்':'Region','கரை':'Bank','படை':'Army','கோவில்':'Temple','சிம்மாசனம்':'Throne','இராஜ்யம்':'Kingdom','சக்கரவர்த்திகள்':'Emperors','சிறிய':'Younger','பழைய':'Old','இளஞ்':'Young',
       'மண்டபம்':'Hall','குடிசை':'Hut','படகோட்டி':'Boatman','மந்திரவாதி':'Sorcerer','புத்த':'Buddhist','பிக்ஷு':'Monk','பிக்ஷுக்கள்':'Monks','விஹாரம்':'Vihara',
       'விஹாரங்கள்':'Viharas','புத்தர்':'Buddha','தமிழ்':'Tamil','அரபு':'Arab','அராபியர்':'Arabs','சீன':'Chinese','குலம்':'Clan','குல':'Clan','தேவி':'Devi','தேவர்':'Devar'}
def one(w):
    if w in WORDS: return WORDS[w]
    for k,v in KNOWN.items():
        if w.rstrip('்')==k or (w.startswith(k) and len(w)-len(k)<=2): return v
    return spell_word(w)
def words(n):
    """A name's words, without the consonant doubled onto a word before the next one (கோடிக்கரைக் குழகர்)."""
    ws=[w for w in re.split(r'[\s\-]+',n.strip()) if w]
    return [re.sub(r'(க்|ச்|த்|ப்)$','',w) if i<len(ws)-1 and len(w)>3 else w for i,w in enumerate(ws)]
def english(n): return ' '.join(one(w) for w in words(n))
def short_stem(w):
    """What stays of a name's word under any case ending or in address: வந்தியத்தேவன் -> வந்தியத்தேவ."""
    m=re.fullmatch(r'(.+?)(ன்|ர்|ள்|ம்)',w)
    return m.group(1) if m and len(m.group(1))>=2 else w.rstrip('்')
def stems(n): return [short_stem(w) for w in words(n)]
if __name__=='__main__':
    for n in ['வீரநாராயண ஏரி','பெரிய பழுவேட்டரையர்','சோழ சாம்ராஜ்யம்','சுந்தர சோழ மகாராஜா','சோழர்','கொள்ளிடம்','இராமர்','ஈழம்','வந்தியத்தேவன்','கோடிக்கரைக் குழகர்','சிவன்']: print(n,'->',english(n),'| stems',stems(n))
