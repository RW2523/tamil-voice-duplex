"""Checks the upload jobs of server.py without any model: the real routes, a knowledge base
in a temporary folder with a stand-in embedder, and a stand-in for the slow reading step.

    .venv/bin/python scripts/upload_check.py
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp(prefix="upload_check_"))
os.environ["DUPLEX_RAG_DIR"] = str(TMP / "store")

import server                                                   # noqa: E402
from duplex.glossary import NameGlossary                        # noqa: E402
from duplex.overview import Overviews                           # noqa: E402
from duplex.rag import KnowledgeBase                            # noqa: E402


class NoEmbedder:
    model_id = "none"

    def docs(self, texts, progress=None):
        for i in range(0, len(texts), 4):                       # reports as the real one does
            time.sleep(SLOW["embed"])
            if progress:
                progress("embedding", min(i + 4, len(texts)), len(texts))
        return np.zeros((len(texts), 4), dtype=np.float32)

    def query(self, text):
        return np.zeros(4, dtype=np.float32)


SLOW = {"embed": 0.0}
TEXT = "\n\n".join(f"பத்தி {i}. இது ஒரு சோதனைக் கோப்பு. அலுவலகம் காலை ஒன்பது மணிக்குத் திறக்கும்; மாலை ஆறு மணிக்கு மூடும்." * 3
                   for i in range(40))
results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, note: str = "") -> None:
    results.append((name, bool(ok)))
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{note}]" if note and not ok else ""))


async def main() -> None:
    hub = server.hub
    hub.kb = KnowledgeBase(TMP / "store", NoEmbedder())
    hub.glossary, hub.about = NameGlossary(TMP / "store"), Overviews(TMP / "store")

    async def no_overview(doc: str) -> str:
        return ""
    hub.build_overview = no_overview
    temp_before = set(Path(tempfile.gettempdir()).glob("tmp*.txt"))
    up = lambda name, text=TEXT: [("files", (name, text.encode(), "text/plain"))]      # noqa: E731

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test", timeout=60) as http:
        # 1. a quick file is answered in the upload request itself, as before
        d = (await http.post("/api/docs", files=up("quick.txt"))).json()
        check("a quick file: results in the upload's own answer", d["done"] and d["results"][0].get("passages", 0) > 0, str(d)[:200])
        check("…and it is listed", any(x["name"] == "quick.txt" for x in d["documents"]) and d["working"] is None)

        # 2. nothing to do: no job is kept
        d = (await http.post("/api/docs", files=[("files", ("notes.exe", b"MZ", "application/octet-stream"))])).json()
        check("an unsupported file: refused at once, no job left behind",
              d["done"] and "Unsupported" in d["results"][0]["error"] and (await http.get(f"/api/docs/jobs/{d['job']}")).status_code == 404)

        # 3. a slow file: the request answers early and the job is followed to the end
        server.UPLOAD_WAIT, SLOW["embed"] = 0.3, 0.15
        t = time.time()
        d = (await http.post("/api/docs", files=up("slow.txt"))).json()
        early = time.time() - t
        check("a slow file: the upload answers early with a job", not d["done"] and d["job"] and early < 2, f"{early:.1f} s {str(d)[:160]}")
        seen, listed = [], None
        for _ in range(200):
            j = (await http.get(f"/api/docs/jobs/{d['job']}")).json()
            if j["done"]:
                break
            seen.append((j["progress"]["step"], j["progress"]["done"], j["progress"]["total"]))
            listed = listed or (await http.get("/api/docs")).json()["working"]
            await asyncio.sleep(0.1)
        counts = [n for s, n, _ in seen if s == "embedding"]
        check("…progress names the file's step and counts passages upward",
              counts and counts == sorted(counts) and len(set(counts)) > 2 and all(t_ > 0 for s, _, t_ in seen if s == "embedding"), str(seen[:6]))
        check("…the document list says an upload is running", bool(listed) and listed["file"] == "slow.txt", str(listed))
        check("…and it ends with the results", j["done"] and j["results"][0].get("passages", 0) > 0 and j["working"] is None
              and any(x["name"] == "slow.txt" for x in j["documents"]), str(j)[:200])

        # 4. three at once run one after another; a fourth is turned away
        SLOW["embed"] = 0.2
        *first, fourth = [r.json() for r in await asyncio.gather(*(http.post("/api/docs", files=up(f"queue{i}.txt")) for i in range(4)))]
        check("a fourth upload while three are unfinished is turned away",
              fourth["done"] and "Try again" in fourth["results"][0].get("error", ""), str(fourth)[:200])
        states = [(await http.get(f"/api/docs/jobs/{x['job']}")).json()["progress"]["state"] for x in first]
        check("…the others wait their turn", states.count("working") <= 1 and "waiting" in states, str(states))
        for _ in range(400):
            done = [(await http.get(f"/api/docs/jobs/{x['job']}")).json() for x in first]
            if all(x["done"] for x in done):
                break
            await asyncio.sleep(0.1)
        names = {x["name"] for x in (await http.get("/api/docs")).json()["documents"]}
        check("…and all three are added", all(x["done"] for x in done) and {"queue0.txt", "queue1.txt", "queue2.txt"} <= names, str(names))

        # 5. a file that cannot be read fails alone, inside the job
        server.UPLOAD_WAIT = 20.0
        d = (await http.post("/api/docs", files=[("files", ("empty.txt", b"  ", "text/plain")), *up("after.txt")])).json()
        by = {x["name"]: x for x in d["results"]}
        check("an unreadable file is reported; the next one in the same upload is still added",
              d["done"] and "error" in by.get("empty.txt", {}) and by.get("after.txt", {}).get("passages", 0) > 0, str(d["results"])[:200])

        # 6. housekeeping
        check("an unknown job is answered 404", (await http.get("/api/docs/jobs/nope")).status_code == 404)
        check("no uploaded file is left on disk", set(Path(tempfile.gettempdir()).glob("tmp*.txt")) <= temp_before)
    bad = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(bad)} of {len(results)} upload checks passed")
    sys.exit(1 if bad else 0)


asyncio.run(main())
