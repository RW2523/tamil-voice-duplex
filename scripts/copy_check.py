"""Checks the admin key and the English copy without any model: the real routes of server.py,
a knowledge base in a temporary folder with a stand-in embedder, and a stand-in for the
checking model that "translates" by rule.

    .venv/bin/python scripts/copy_check.py
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp(prefix="copy_check_"))
os.environ["DUPLEX_RAG_DIR"] = str(TMP / "store")
os.environ["DUPLEX_ADMIN_KEY_FILE"] = str(TMP / "admin_key")

import server                                                   # noqa: E402
from duplex import twin                                         # noqa: E402
from duplex.glossary import NameGlossary                        # noqa: E402
from duplex.overview import Overviews                           # noqa: E402
from duplex.rag import KnowledgeBase                            # noqa: E402


class NoEmbedder:
    model_id = "none"

    def docs(self, texts, progress=None):
        return np.zeros((len(texts), 4), dtype=np.float32)

    def query(self, text):
        return np.zeros(4, dtype=np.float32)


# A small Tamil "book": two people and a town named throughout, and a horse.
PARAGRAPH = ("வந்தியத்தேவன் அன்று காலை பழையாறை நகருக்குப் புறப்பட்டான். வழியில் அவன் ஒரு குதிரை ஏறி ஆற்றைக் கடந்தான். "
             "குந்தவை தேவியிடம் ஓலையைக் கொடுக்க வேண்டும் என்று அவன் நினைத்தான். பழையாறையில் குந்தவையின் அரண்மனை இருந்தது. "
             "இது பத்தி எண் {i}; வந்தியத்தேவனுக்கு நீண்ட பயணம் காத்திருந்தது.")
TEXT = "\n\n".join(PARAGRAPH.format(i=i) for i in range(1, 31))
BARE = {"வந்தியத்தேவன்": "Vandiyathevan", "குந்தவை": "Kundavai", "பழையாறை": "Old Arai", "குதிரை": "Horse"}
calls = {"names": 0, "word": 0, "translate": 0, "head": 0, "down": False}


async def fake_ask(self, system: str, user: str, max_tokens: int) -> str:
    if calls["down"]:
        raise RuntimeError("the checking model is not answering (test)")
    await asyncio.sleep(0)
    if system == twin.NAMES_SYS:
        calls["names"] += 1
        # (an ordinary word is listed now and then, as the real model does, not every time)
        sometimes = re.search(r"எண் \d*[05];", user)
        return "\n".join(n for n in BARE if n.rstrip("்")[:-1] in user and (n != "குதிரை" or sometimes))
    if system == twin.WORD_SYS:
        calls["word"] += 1
        return BARE.get(user, "thing")
    if system == twin.HEAD_SYS:
        calls["head"] += 1
        return "A heading"
    calls["translate"] += 1
    names = re.findall(r"^.+ = (.+)$", user, flags=re.M)
    passage = user.split("Passage:\n", 1)[1]
    return ("This passage tells of " + ", ".join(names) + " and of a horse. ") + "The journey was long. " * (len(passage) // 60)


results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, note: str = "") -> None:
    results.append((name, bool(ok)))
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{note}]" if note and not ok else ""))


async def wait_copy(http) -> dict:
    for _ in range(300):
        d = (await http.get("/api/docs")).json()
        if d["copying"] and d["copying"]["state"] != "working":
            return d
        await asyncio.sleep(0.05)
    return d


async def main() -> None:
    hub = server.hub
    hub.kb = KnowledgeBase(TMP / "store", NoEmbedder())
    hub.glossary, hub.about = NameGlossary(TMP / "store"), Overviews(TMP / "store")

    async def no_overview(doc: str) -> str:
        return ""

    async def all_up() -> dict:
        return {"llm": True, "answer_check": True}
    hub.build_overview = no_overview
    server.backends_up = all_up
    twin.Model.ask = fake_ask
    up = [("files", ("book.txt", TEXT.encode(), "text/plain"))]
    key = {"X-Admin-Key": "correct horse battery"}

    # ---- spellings: the rule gives every name of the trial copy the spelling it had there
    trial = ROOT / "data" / "twin_trial" / "twin_glossary.json"
    if trial.exists():
        pairs = [(en, ta) for names in json.loads(trial.read_text(encoding="utf-8")).values() for en, ta in names.items()]
        off = [(ta, en, twin.spell(ta)) for en, ta in pairs if twin.spell(ta) != en]
        check(f"the spelling rule reproduces the {len(pairs)} spellings of the trial copy", not off, str(off[:3]))
    check("a name is found under its endings and not inside another word",
          bool(twin.pattern("வந்தியத்தேவன்").search("அவன் வந்தியத்தேவனுடைய குதிரை")) and not twin.pattern("குந்தவை").search("மகுந்தவை"))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test", timeout=60) as http:
        # ---- the lock
        check("no key set: anyone may change the documents", (await http.get("/api/admin")).json() == {"ok": True, "locked": False})
        d = (await http.post("/api/docs", files=up)).json()
        check("…and an upload goes through", d["done"] and d["results"][0].get("passages", 0) >= 20, str(d)[:200])
        doc_id = d["results"][0]["doc_id"]
        (TMP / "admin_key").write_text("correct horse battery\n")
        codes = [(await http.post("/api/docs", files=up)).status_code,
                 (await http.delete(f"/api/docs/{doc_id}")).status_code,
                 (await http.put(f"/api/glossary/{doc_id}", json={"names": {}})).status_code,
                 (await http.post(f"/api/glossary/{doc_id}/rebuild", json={})).status_code,
                 (await http.post(f"/api/docs/{doc_id}/english")).status_code]
        check("key set: adding, removing, editing names and copying are refused without it", codes == [401] * 5, str(codes))
        check("…reading stays open", (await http.get("/api/docs")).status_code == 200 and (await http.get(f"/api/glossary/{doc_id}")).status_code == 200)
        server.asyncio.sleep, real_sleep = (lambda s: real_sleep(0)), asyncio.sleep       # the 1 s penalty, skipped here
        check("…a wrong key is refused", (await http.get("/api/admin", headers={"X-Admin-Key": "guess"})).status_code == 401)
        check("…the right key is let through", (await http.get("/api/admin", headers=key)).json() == {"ok": True, "locked": True})
        for _ in range(9):
            await http.get("/api/admin", headers={"X-Admin-Key": "guess"})
        check("…after ten wrong keys in a minute everyone waits", (await http.get("/api/admin", headers=key)).status_code == 429)
        server._wrong_keys.clear()
        server.asyncio.sleep = real_sleep

        # ---- the English copy
        calls["down"] = True
        r = await http.post(f"/api/docs/{doc_id}/english", headers=key)
        d = await wait_copy(http)
        check("checking model away: the copy stops and says why", r.status_code == 200 and d["copying"]["state"] == "failed"
              and "not answering" in d["copying"]["error"], str(d["copying"]))
        calls["down"] = False
        await http.post(f"/api/docs/{doc_id}/english", headers=key)
        d = await wait_copy(http)
        docs = {x["name"]: x for x in d["documents"]}
        copy = docs.get("book.txt · English copy")
        n = docs["book.txt"]["passages"]
        check("a second press finishes it: an English document of the same file, passage for passage",
              d["copying"]["state"] == "done" and copy and copy["language"] == "en" and copy["passages"] == n and copy["copy"] == "is"
              and docs["book.txt"]["copy"] == "ready", str(d)[:300])
        names = hub.glossary.entry("book.txt · English copy")
        check("names kept to one spelling, with their Tamil form; the horse is not a name",
              names["names"] == {"Vandiyathevan": "வந்தியத்தேவன்", "Kundavai": "குந்தவை", "Pazhaiyarai": "பழையாறை"}
              and names.get("copy_of") == "book.txt", str(names))
        mine = [c for c in hub.kb.chunks if c.doc == "book.txt · English copy"]
        src = {c.seq: c for c in hub.kb.chunks if c.doc == "book.txt"}
        check("each English passage holds the fixed spellings and no Tamil letters",
              all("Vandiyathevan" in c.text and "Pazhaiyarai" in c.text and not twin.TA.search(c.text) for c in mine), mine[0].text[:120] if mine else "")
        check("the copy's names are not given to the speech recogniser", hub.hints() is None or "பழையாறை" not in (hub._hints_key or ()))
        before = dict(calls)
        chunks, _ = await twin.make([c for c in hub.kb.chunks if c.doc == "book.txt"], next((TMP / "store" / "english_copy").iterdir()),
                                    twin.Model(None, "http://x", "m", {}), lambda *a: None)
        check("made again, nothing is asked of the model twice", dict(calls) == before and len(chunks) == n, f"{before} -> {calls}")
        d = (await http.delete(f"/api/docs/{doc_id}", headers=key)).json()
        check("removing the Tamil file removes its copy, the copy's name list and the work kept for it",
              not d["documents"] and "book.txt · English copy" not in hub.glossary.docs
              and not list((TMP / "store" / "english_copy").iterdir()), str(d)[:200])
    bad = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(bad)} of {len(results)} checks passed")
    sys.exit(1 if bad else 0)


asyncio.run(main())
