"""Make LLM text speakable by a Tamil TTS: strip markup, spell digits in Tamil."""
from __future__ import annotations

import re

_ONES = ["பூஜ்ஜியம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"]
_TEENS = ["பத்து", "பதினொன்று", "பன்னிரண்டு", "பதிமூன்று", "பதினான்கு", "பதினைந்து",
          "பதினாறு", "பதினேழு", "பதினெட்டு", "பத்தொன்பது"]
_TENS = ["", "", "இருபது", "முப்பது", "நாற்பது", "ஐம்பது", "அறுபது", "எழுபது", "எண்பது", "தொண்ணூறு"]
_TENS_JOIN = ["", "", "இருபத்து", "முப்பத்து", "நாற்பத்து", "ஐம்பத்து", "அறுபத்து", "எழுபத்து",
              "எண்பத்து", "தொண்ணூற்று"]
_HUND = ["", "நூறு", "இருநூறு", "முந்நூறு", "நானூறு", "ஐந்நூறு", "அறுநூறு", "எழுநூறு", "எண்ணூறு",
         "தொள்ளாயிரம்"]
_HUND_JOIN = ["", "நூற்று", "இருநூற்று", "முந்நூற்று", "நானூற்று", "ஐந்நூற்று", "அறுநூற்று",
              "எழுநூற்று", "எண்ணூற்று", "தொள்ளாயிரத்து"]
_THOU_PREFIX = ["", "ஓர்", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"]


def _below_100(n: int) -> str:
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n - 10]
    t, o = divmod(n, 10)
    return _TENS[t] if o == 0 else f"{_TENS_JOIN[t]} {_ONES[o]}"


def _below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    if h == 0:
        return _below_100(r)
    return _HUND[h] if r == 0 else f"{_HUND_JOIN[h]} {_below_100(r)}"


def number_to_tamil(n: int) -> str:
    """Cardinal number in Tamil words (Indian grouping: thousand, lakh, crore)."""
    if n < 0:
        return "கழித்தல் " + number_to_tamil(-n)
    if n < 1000:
        return _below_1000(n)
    parts: list[str] = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thou, rest = divmod(n, 1000)
    if crore:
        parts.append(f"{'ஒரு' if crore == 1 else number_to_tamil(crore)} கோடி")
    if lakh:
        head = "ஒரு" if lakh == 1 else _below_100(lakh)
        parts.append(f"{head} லட்சம்" if not (thou or rest) else f"{head} லட்சத்து")
    if thou:
        if thou == 1:
            parts.append("ஆயிரம்" if rest == 0 else "ஆயிரத்து")
        else:
            head = _THOU_PREFIX[thou] if thou < 10 else _below_100(thou)
            parts.append(f"{head} ஆயிரம்" if rest == 0 else f"{head} ஆயிரத்து")
    if rest:
        parts.append(_below_1000(rest))
    return " ".join(parts)


_MD = re.compile(r"[*_`#>~|\[\]{}<>]+")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F\U0001F1E6-\U0001F1FF‍]+")
# Digits glued to Latin letters ("X2", or "le7ers" from a damaged PDF) are not numbers to read out.
_NUM = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?(?![A-Za-z])")
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)


def _spell_number(m: re.Match) -> str:
    raw = m.group(0).replace(",", "")
    if "." in raw:
        whole, frac = raw.split(".", 1)
        digits = " ".join(_ONES[int(d)] for d in frac)
        return f"{number_to_tamil(int(whole or 0))} புள்ளி {digits}"
    if len(raw) > 9:                       # phone-number-like: read digit by digit
        return " ".join(_ONES[int(d)] for d in raw)
    return number_to_tamil(int(raw))


_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_to_english(n: int) -> str:
    if n < 0:
        return "minus " + number_to_english(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _EN_TENS[t] + (f" {_EN_ONES[o]}" if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES[h]} hundred" + (f" {number_to_english(r)}" if r else "")
    for size, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")):
        if n >= size:
            q, r = divmod(n, size)
            return f"{number_to_english(q)} {name}" + (f" {number_to_english(r)}" if r else "")
    return str(n)


def _spell_number_en(m: re.Match) -> str:
    raw = m.group(0).replace(",", "")
    if "." in raw:
        whole, frac = raw.split(".", 1)
        return f"{number_to_english(int(whole or 0))} point " + " ".join(_EN_ONES[int(d)] for d in frac)
    if len(raw) > 9:
        return " ".join(_EN_ONES[int(d)] for d in raw)
    return number_to_english(int(raw))


def strip_reasoning(text: str) -> str:
    return _THINK.sub("", text)


def for_speech(text: str, lang: str = "ta") -> str:
    """Text as the TTS should read it, in the conversation language."""
    t = strip_reasoning(text)
    t = re.sub(r"\[\d+\]", " ", t)                      # passage markers like [1]
    t = _EMOJI.sub(" ", t)
    t = _MD.sub(" ", t)
    t = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", t)          # leading list marker
    t = _TIME.sub(lambda m: f"{m.group(1)} {m.group(2)}" if m.group(2) != "00" else m.group(1), t)   # 9:30 -> "9 30"
    if lang == "en":
        t = t.replace("%", " percent").replace("₹", " rupees ").replace("&", " and ")
        t = _NUM.sub(_spell_number_en, t)
    else:
        t = t.replace("%", " சதவீதம்").replace("₹", " ரூபாய் ").replace("&", " மற்றும் ")
        t = _NUM.sub(_spell_number, t)
    return re.sub(r"\s+", " ", t).strip()


def is_speakable(text: str) -> bool:
    """True if there is at least one letter left to pronounce."""
    return any(c.isalpha() for c in text)
