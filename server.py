"""Tamil duplex voice agent — FastAPI + WebSocket front for `duplex.session`.

Wire protocol (one WebSocket, /ws):
  client -> server   binary : mic audio, PCM16 mono 16 kHz, any packet size
                     text   : {"type":"start"|"stop"|"interrupt"|"reset"}
                              {"type":"text","text":...}             typed turn
                              {"type":"llm","name":...}              switch LLM
                              {"type":"voice","name":...}            switch voice
                              {"type":"lang","name":"ta"|"en"}       conversation language
                              {"type":"playback","turn":n,"id":k,"event":"start"|"end"}
  server -> client   text   : state / speech_start / user_partial / user_final /
                              audio (header) / audio_end / turn_end / stop / duck /
                              unduck / barge_in / barge_rejected / metrics / error
                     binary : PCM16 mono for the preceding "audio" header
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import logging
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import tempfile

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
import numpy as np
import soundfile as sf
from fastapi.responses import FileResponse, JSONResponse, Response

from duplex import twin
from duplex.config import Settings, llm_backends
from duplex.glossary import MAX_NAMES, extract_names
from duplex.models import ModelHub, StreamingLLM
from duplex.session import VoiceSession
from duplex.textnorm import for_speech, is_speakable

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)       # one line per model request otherwise
log = logging.getLogger("duplex.server")

settings = Settings()
hub = ModelHub(settings)
WEB = Path(__file__).parent / "web"


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("loading ASR (%s) and the MMS voice…", settings.asr)
    await asyncio.to_thread(hub.load)
    log.info("ready: ASR=%s voice=%s default LLM=%s knowledge base: %d passages (%s)", hub.asr_name,
             await hub.default_voice(), settings.llm, len(hub.kb.chunks), settings.embed_model)
    startup = asyncio.create_task(hub.ensure_overviews())   # descriptions for documents that have none yet
    keeper = asyncio.create_task(snapshots())
    yield
    startup.cancel()
    keeper.cancel()


async def snapshots() -> None:
    """A dated copy of the knowledge base once a day (the last seven are kept): uploads and
    deletes are public, and the hand-corrected names exist nowhere else."""
    while True:
        try:
            async with ingest_lock:
                made = await asyncio.to_thread(hub.kb.snapshot)
            if made:
                log.info("knowledge base snapshot written to %s", made)
        except Exception:
            log.exception("knowledge base snapshot failed")
        await asyncio.sleep(6 * 3600)


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------------- the lock
# Asking questions is open to everyone with the link. Changing the knowledge base (adding and
# removing files, editing name lists, making English copies) is open too UNLESS an admin key
# has been set: `./run.sh lock` asks for one in the terminal and writes it to KEY_FILE, and
# from then on those requests need it in an X-Admin-Key header (the page asks for it once and
# remembers it in that browser). `./run.sh unlock` removes it. The file is read at each
# request, so neither needs a restart.
KEY_FILE = Path(os.getenv("DUPLEX_ADMIN_KEY_FILE") or Path.home() / ".config" / "tamil-duplex" / "admin_key")
_wrong_keys: list[float] = []


def admin_key() -> str:
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


async def editor(request: Request) -> None:
    """Lets a request that changes the knowledge base through, or answers 401."""
    key = admin_key()
    if not key:
        return
    now = time.monotonic()
    _wrong_keys[:] = [t for t in _wrong_keys if now - t < 60]
    if len(_wrong_keys) >= 10:                      # ten wrong keys a minute, from anyone: wait
        raise HTTPException(429, "Too many wrong keys. Try again in a minute.")
    given = request.headers.get("x-admin-key", "")
    if hmac.compare_digest(given.encode(), key.encode()):
        return
    if given:
        _wrong_keys.append(now)
        await asyncio.sleep(1.0)
    raise HTTPException(401, "locked")


@app.get("/api/admin", dependencies=[Depends(editor)])
async def admin_check() -> JSONResponse:
    """200 if this request may change the knowledge base (the page tries a key with it)."""
    return JSONResponse({"ok": True, "locked": bool(admin_key())})


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/info")
async def info() -> JSONResponse:
    backends = []
    for b in llm_backends().values():
        llm = StreamingLLM(b)
        backends.append({"name": b.name, "label": b.label, "up": await llm.available()})
        await llm.aclose()
    return JSONResponse({"asr": hub.asr_name, "voices": await hub.voices(),
                         "lang": settings.language, "embed_model": settings.embed_model,
                         "max_upload_mb": settings.max_upload_mb,
                         "default_voice": await hub.default_voice(),
                         "default_llm": settings.llm, "llms": backends, "hold_ms": settings.hold_ms,
                         "locked": bool(admin_key())})


@app.get("/voices")
async def voices_page() -> FileResponse:
    return FileResponse(WEB / "voices.html")


audition = asyncio.Lock()      # one audition at a time: the voice is shared with the callers


@app.get("/api/tts")
async def tts(text: str, voice: str = "mms") -> Response:
    """One sentence in one voice, as a WAV — for auditioning voices."""
    text = for_speech(text[:400])[:240]
    if voice not in [v["id"] for v in await hub.voices()] or not is_speakable(text):
        return JSONResponse({"error": "unknown voice or empty text"}, status_code=400)
    if audition.locked():
        return JSONResponse({"error": "Another sample is being made; try again in a moment."}, status_code=429)
    t0, first, parts, rate = time.perf_counter(), None, [], 16000
    async with audition:
        async for wav, rate in hub.speak(text, voice):
            first = first or time.perf_counter() - t0
            parts.append(wav)
    wav = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, rate, format="WAV", subtype="PCM_16")
    total = time.perf_counter() - t0
    return Response(buf.getvalue(), media_type="audio/wav", headers={
        "X-First-Audio-Ms": str(round((first or total) * 1000)), "X-Total-Ms": str(round(total * 1000)),
        "X-Audio-Seconds": f"{wav.size / rate:.2f}", "Cache-Control": "no-store",
        "Access-Control-Expose-Headers": "X-First-Audio-Ms, X-Total-Ms, X-Audio-Seconds"})


# ---------------------------------------------------------------- knowledge base
ALLOWED = {".pdf", ".docx", ".txt", ".md"}
MAX_QUESTION = 500                              # characters of a typed question
ingest_lock = asyncio.Lock()                    # one file is embedded at a time
background: set[asyncio.Task] = set()           # glossary builds in flight (kept referenced)


def kb_summary() -> dict:
    docs = hub.kb.documents()
    present = {d["name"] for d in docs}
    for d in docs:
        g = hub.glossary.entry(d["name"])
        d["names"] = sum(1 for v in g["names"].values() if v)
        d["names_status"] = g["status"]
        # English copy (twin.py): "is" one, or for a Tamil document "ready" | "working" | "none"
        if twin.is_copy(d["name"]):
            d["copy"] = "is"
        elif d["language"] == "ta":
            d["copy"] = ("ready" if any(c in present for c in hub.glossary.copies_of(d["name"]))
                         else "working" if copying.get("state") == "working" and copying.get("file") == twin.file_of(d["name"])
                         else "none")
    for t in [t for t in background if t.done()]:
        background.discard(t)
    working = next((job_view(j) for j in jobs.values() if j["state"] != "done"), None)
    return {"documents": docs, "passages": len(hub.kb.chunks), "working": working, "copying": dict(copying) or None}


def doc_name(doc_id: str) -> str | None:
    return next((c.doc for c in hub.kb.chunks if c.doc_id == doc_id), None)


@app.get("/api/glossary/{doc_id}")
async def glossary_get(doc_id: str) -> JSONResponse:
    """The names found in a document and their Tamil spellings (editable)."""
    name = doc_name(doc_id)
    if name is None:
        return JSONResponse({"error": "no such document"}, status_code=404)
    g = hub.glossary.entry(name)
    text = "\n".join(c.text for c in hub.kb.chunks if c.doc == name and c.lang == "en")
    counts = dict(await asyncio.to_thread(extract_names, text))
    rows = [{"en": en, "ta": g["names"].get(en, ""), "count": n} for en, n in counts.items()]
    rows += [{"en": en, "ta": ta, "count": 0} for en, ta in g["names"].items() if en not in counts]
    return JSONResponse({"doc": name, "title": g["title"], "status": g["status"], "names": rows})


@app.put("/api/glossary/{doc_id}", dependencies=[Depends(editor)])
async def glossary_put(doc_id: str, body: dict) -> JSONResponse:
    """Save edited spellings: {"names": {english: tamil, …}, "title": optional}."""
    name = doc_name(doc_id)
    if name is None:
        return JSONResponse({"error": "no such document"}, status_code=404)
    given = body.get("names") if isinstance(body.get("names"), dict) else {}
    names = {str(k): str(v) for k, v in list(given.items())[:MAX_NAMES]}
    title = body.get("title")
    hub.glossary.put(name, names=names, title=str(title) if title is not None else None, status="ready")
    return JSONResponse({"saved": len([v for v in names.values() if v.strip()])})


@app.post("/api/glossary/{doc_id}/rebuild", dependencies=[Depends(editor)])
async def glossary_rebuild(doc_id: str, body: dict) -> JSONResponse:
    """Fill the empty spellings again, optionally with a corrected title for context."""
    name = doc_name(doc_id)
    if name is None:
        return JSONResponse({"error": "no such document"}, status_code=404)
    title = str(body.get("title") or "").strip() or None
    if hub.glossary.entry(name)["status"] == "building":     # one build per document at a time
        return JSONResponse({"status": "building"})
    hub.glossary.put(name, status="building")
    background.add(asyncio.create_task(hub.build_glossary(name, title)))
    return JSONResponse({"status": "building"})


@app.get("/api/docs")
async def docs_list() -> JSONResponse:
    return JSONResponse(kb_summary())


# An upload runs as a job. A book takes minutes to read and index, longer than a browser
# (or the public tunnel, about 100 s) waits for one response: the request answers within
# UPLOAD_WAIT with whatever is finished, and the page asks /api/docs/jobs/{id} for the rest.
UPLOAD_WAIT = 20.0                              # seconds the upload request itself waits
MAX_WAITING = 3                                 # unfinished uploads accepted at a time
jobs: dict[str, dict] = {}                      # id -> job; finished ones are dropped beyond the last 20


def job_view(job: dict) -> dict:
    """What the page shows of a job: state "waiting" | "working" | "done", the file in hand,
    its step ("reading", "cutting", "embedding", "saving") and passages embedded so far."""
    return {k: job[k] for k in ("id", "state", "file", "step", "done", "total")}


def job_answer(job: dict) -> dict:
    return {"job": job["id"], "done": job["state"] == "done", "results": job["results"],
            "progress": job_view(job), **kb_summary()}


async def run_job(job: dict, items: list[tuple[str, Path]]) -> None:
    """Reads and indexes the files of one upload, one after another, one upload at a time."""
    try:
        async with ingest_lock:
            job["state"] = "working"
            for name, path in items:
                job.update(file=name, step="reading", done=0, total=0)

                def progress(step: str, done: int = 0, total: int = 0) -> None:
                    job.update(step=step, done=done, total=total)

                if len(hub.kb.chunks) >= settings.max_passages:
                    job["results"].append({"name": name, "error": "The knowledge base is full."})
                    continue
                try:
                    # One document, or one per part for a book too large to be a single one.
                    for summary in await asyncio.to_thread(hub.kb.add_documents, path, name, progress):
                        job["results"].append(summary)
                        doc = summary["name"]
                        if summary["language"] == "en":  # Tamil spellings for its names, in the background
                            # (spellings already there are kept: uploading a file again must not
                            # throw away the ones corrected by hand)
                            hub.glossary.put(doc, status="building")
                            background.add(asyncio.create_task(hub.build_glossary(doc)))
                        background.add(asyncio.create_task(hub.build_overview(doc)))   # what the document is, for search
                except ValueError as exc:
                    job["results"].append({"name": name, "error": str(exc)})
                except Exception:
                    log.exception("could not read %s", name)
                    job["results"].append({"name": name, "error": "Could not read this file."})
            drop_stale_copies()                     # a file uploaded again has lost its English copy
    finally:
        for _, path in items:
            path.unlink(missing_ok=True)
        job.update(state="done", file="", step="", done=0, total=0)


@app.post("/api/docs", dependencies=[Depends(editor)])
async def docs_upload(files: list[UploadFile]) -> JSONResponse:
    """Add PDF / Word / text files (Tamil or English) to the shared knowledge base.
    Only the extracted text is kept; the uploaded file itself is discarded.
    Answers with the results if the files are done within UPLOAD_WAIT, otherwise with
    "done": false and the job to ask about."""
    limit = settings.max_upload_mb * 1024 * 1024
    results: list[dict] = []
    read: list[tuple[str, str, bytes]] = []
    for f in files[:10]:
        name = Path(f.filename or "file").name or "file"
        suffix = Path(name).suffix.lower()
        if len(name) > 120:                         # keep the extension of a very long name
            name = name[: 120 - len(suffix)] + suffix
        if suffix not in ALLOWED:
            results.append({"name": name, "error": "Unsupported type. Use PDF, Word (.docx) or text."})
            continue
        data = await f.read(limit + 1)
        if len(data) > limit:
            results.append({"name": name, "error": f"Larger than {settings.max_upload_mb} MB."})
            continue
        read.append((name, suffix, data))
    # From here to the job being listed nothing waits, so two uploads cannot both slip in.
    items: list[tuple[str, Path]] = []
    if sum(j["state"] != "done" for j in jobs.values()) >= MAX_WAITING:
        results += [{"name": name, "error": "Other uploads are still being read. Try again in a few minutes."}
                    for name, _, _ in read]
    else:
        for name, suffix, data in read:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(data)
            items.append((name, Path(tmp.name)))
    job = {"id": uuid.uuid4().hex[:12], "state": "waiting" if items else "done", "file": "", "step": "",
           "done": 0, "total": 0, "results": results}
    if not items:
        return JSONResponse(job_answer(job))
    jobs[job["id"]] = job
    for old in [k for k, j in jobs.items() if j["state"] == "done"][:-20]:
        del jobs[old]
    task = asyncio.create_task(run_job(job, items))
    background.add(task)
    try:
        await asyncio.wait_for(asyncio.shield(task), UPLOAD_WAIT)
    except asyncio.TimeoutError:
        pass
    return JSONResponse(job_answer(job))


@app.get("/api/docs/jobs/{job_id}")
async def docs_job(job_id: str) -> JSONResponse:
    """How an upload is getting on, and its results once it is done."""
    job = jobs.get(job_id)
    if job is None:                                 # unknown, or the server restarted meanwhile
        return JSONResponse({"error": "no such upload"}, status_code=404)
    return JSONResponse(job_answer(job))


@app.delete("/api/docs/{doc_id}", dependencies=[Depends(editor)])
async def docs_delete(doc_id: str) -> JSONResponse:
    name = doc_name(doc_id)
    async with ingest_lock:
        removed = await asyncio.to_thread(hub.kb.delete, doc_id)
        for copy in (hub.glossary.copies_of(name) if name else []):      # its English copy goes with it
            removed += await asyncio.to_thread(hub.kb.delete_named, copy)
    if name:
        hub.glossary.remove(name)
        hub.about.remove(name)
    drop_stale_copies()
    return JSONResponse({"removed_passages": removed, **kb_summary()})


# ---------------------------------------------------------------- English copies (duplex/twin.py)
# A Tamil file can be given a machine-made English copy, which the answering model reads
# more reliably than literary Tamil. It takes the checking model about 0.75 s a passage (an
# hour and a half for a novel), so it is made on request, one file at a time, in the
# background; the page shows how far it is.
copying: dict = {}              # the copy in hand or the last one: file, state, step, done, total, error


def drop_stale_copies() -> None:
    """Forgets the name lists and descriptions of copies whose passages are gone (the Tamil
    file was removed or uploaded again)."""
    present = {c.doc for c in hub.kb.chunks}
    for doc, entry in list(hub.glossary.docs.items()):
        if entry.get("copy_of") and doc not in present:
            hub.glossary.remove(doc)
            hub.about.remove(doc)
    files = {twin.file_of(doc) for doc in present}
    for work in (Path(settings.rag_dir) / "english_copy").glob("*"):     # work kept for a file that is gone
        try:
            if work.is_dir() and (work / "file").read_text(encoding="utf-8") not in files and copying.get("state") != "working":
                shutil.rmtree(work, ignore_errors=True)
        except OSError:
            continue


async def run_copy(file: str, source: list) -> None:
    def progress(step: str, done: int = 0, total: int = 0) -> None:
        copying.update(step=step, done=done, total=total)
    try:
        model = twin.Model(hub._http, settings.check_url, settings.check_model, json.loads(settings.check_extra or "{}"))
        work = Path(settings.rag_dir) / "english_copy" / (re.sub(r"[^\w.-]+", "_", file)[:60] + "-" + hashlib.md5(file.encode()).hexdigest()[:8])
        work.mkdir(parents=True, exist_ok=True)
        (work / "file").write_text(file, encoding="utf-8")
        chunks, docs = await twin.make(source, work, model, progress, lambda: talking() > 0)
        if not chunks:
            raise RuntimeError("no passage could be translated")
        async with ingest_lock:
            here = {c.id for c in hub.kb.chunks}
            if any(c.id not in here for c in source):
                raise RuntimeError("the file was changed while its copy was being made; start the copy again")
            await asyncio.to_thread(hub.kb.add_chunks, chunks, progress)
        for doc, entry in docs.items():
            hub.glossary.put(doc, title=hub.glossary.entry(entry["copy_of"])["title"], status="ready",
                             names=entry["names"], copy_of=entry["copy_of"])
            await hub.build_overview(doc)
        copying.update(state="done", step="", done=len(chunks), total=len(source))
        log.info("English copy of %s added: %d passages in %d documents", file, len(chunks), len(docs))
    except Exception as exc:
        log.exception("English copy of %s failed", file)
        copying.update(state="failed", error=str(exc) if isinstance(exc, RuntimeError) else "The copy could not be made.")


@app.post("/api/docs/{doc_id}/english", dependencies=[Depends(editor)])
async def english_copy(doc_id: str) -> JSONResponse:
    """Start (or go on with) the English copy of the Tamil file this document belongs to."""
    name = doc_name(doc_id)
    if name is None:
        return JSONResponse({"error": "no such document"}, status_code=404)
    file = twin.file_of(name)
    source = [c for c in hub.kb.chunks if twin.file_of(c.doc) == file and c.lang == "ta" and not twin.is_copy(c.doc)]
    if not source:
        return JSONResponse({"error": "This file has no Tamil passages."}, status_code=400)
    if not settings.check_url or not (await backends_up()).get("answer_check"):
        return JSONResponse({"error": "The checking model, which makes the copy, is not running."}, status_code=503)
    if copying.get("state") == "working":
        return JSONResponse({"error": "Another English copy is being made. Try again when it is done."}, status_code=429)
    if len(hub.kb.chunks) + len(source) > settings.max_passages:
        return JSONResponse({"error": "The knowledge base has no room for the copy."}, status_code=400)
    copying.clear()
    copying.update(file=file, state="working", step="starting", done=0, total=len(source), error="")
    background.add(asyncio.create_task(run_copy(file, source)))
    return JSONResponse(kb_summary())


_probe: dict = {"at": 0.0, "parts": {}}


async def backends_up() -> dict[str, bool]:
    """Which of the servers this one depends on answer right now (asked at most every 5 s)."""
    if time.monotonic() - _probe["at"] < 5.0:
        return _probe["parts"]
    llms = llm_backends()

    async def up(url: str) -> bool:
        try:
            return (await hub._http.get(url, timeout=1.5)).status_code == 200
        except Exception:
            return False
    names = {"llm": f"{llms[settings.llm].url}/models", "translator": f"{llms[settings.translate_llm].url}/models",
             "voice": f"{settings.parler_url}/health"}
    if settings.check_url:
        names["answer_check"] = f"{settings.check_url.rstrip('/')}/models"
    found = await asyncio.gather(*(up(u) for u in names.values()))
    _probe.update(at=time.monotonic(), parts=dict(zip(names, found)))
    return _probe["parts"]


@app.get("/api/health")
async def health() -> JSONResponse:
    """200 while callers can be answered; 503 when the answering model is down. The other
    parts are reported but do not fail the check: without the voice server the plain voice
    is used, without the translator or the answer check the answers are only less good."""
    parts = await backends_up()
    ok = bool(parts.get("llm")) and hub.kb is not None
    return JSONResponse({"ok": ok, **parts, "sessions": talking(), "connected": len(sessions),
                         "max_sessions": settings.max_sessions, "passages": len(hub.kb.chunks) if hub.kb else 0},
                        status_code=200 if ok else 503)


sessions: dict[int, VoiceSession] = {}
BUSY = "All lines are busy right now — please try again in a minute."
MAX_PACKET = 64_000            # bytes of microphone audio in one message (2 s); browsers send a few KB
IDLE_STOP_S = 600.0            # a caller who has said nothing for this long is put on hold
IDLE_CLOSE_S = 3600.0          # and a connection left on hold this long is closed


def talking() -> int:
    """Callers in a conversation. An open page that has not pressed Start costs nothing."""
    return sum(1 for s in sessions.values() if s.state.value != "idle")


@app.websocket("/ws")
async def ws(sock: WebSocket) -> None:
    await sock.accept()
    if len(sessions) >= 4 * settings.max_sessions:
        await sock.send_text(json.dumps({"type": "error", "message": BUSY}))
        await sock.close(code=1013)
        return
    out: asyncio.Queue = asyncio.Queue()
    session = VoiceSession(hub, settings, out.put_nowait)
    session.voice = await hub.default_voice()
    sessions[id(sock)] = session
    opened, heard = time.monotonic(), 0.0

    async def writer() -> None:
        # Single writer keeps order: an "audio" header is always followed by its PCM.
        while True:
            item = await out.get()
            if isinstance(item, (bytes, bytearray)):
                await sock.send_bytes(item)
            else:
                await sock.send_text(json.dumps(item, ensure_ascii=False))

    async def minder() -> None:
        # Six lines are shared by everyone: a forgotten tab must not hold one for ever.
        while True:
            await asyncio.sleep(30)
            quiet = time.monotonic() - session.last_active
            if session.state.value == "listening" and quiet > IDLE_STOP_S:
                session.stop()
                out.put_nowait({"type": "error", "message": "Stopped after ten quiet minutes. Press the button to talk again."})
            elif session.state.value == "idle" and quiet > IDLE_CLOSE_S:
                await sock.close(code=1000)
                return

    def may_start() -> bool:
        if session.state.value != "idle" or talking() < settings.max_sessions:
            return True
        out.put_nowait({"type": "error", "message": BUSY})
        return False

    tasks = [asyncio.create_task(writer()), asyncio.create_task(minder())]
    out.put_nowait({"type": "state", "state": session.state.value})
    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is not None:
                # Microphone audio arrives in real time. Anything much faster, or in huge
                # pieces, is not a microphone, and would keep the whole server busy.
                heard += len(data) / 32000.0
                if len(data) <= MAX_PACKET and heard <= 10.0 + 1.5 * (time.monotonic() - opened):
                    session.feed(data[: len(data) - len(data) % 2])
                continue
            try:
                m = json.loads(msg.get("text") or "{}")
                if not isinstance(m, dict):
                    continue
                kind = m.get("type")
                if kind == "start":
                    if may_start():
                        session.start()
                elif kind == "stop":
                    session.stop()
                elif kind == "interrupt":
                    session.interrupt()
                elif kind == "reset":
                    session.reset_history()
                elif kind == "text":
                    if may_start():
                        if session.state.value == "idle":
                            session.start()
                        session.submit_text(str(m.get("text", ""))[:MAX_QUESTION])
                elif kind == "llm":
                    await session.set_llm(str(m.get("name", "")))
                elif kind == "lang":
                    session.set_lang(str(m.get("name", "")))
                elif kind == "voice":
                    if str(m.get("name", "")) in [v["id"] for v in await hub.voices()]:
                        session.set_voice(str(m["name"]))
                elif kind == "playback":
                    session.playback(int(m.get("turn", -1)), int(m.get("id", -1)), str(m.get("event", "")))
            except (ValueError, TypeError):             # malformed message: ignore it, keep the caller
                continue
    except (WebSocketDisconnect, RuntimeError):         # RuntimeError: receive after the socket closed
        pass
    finally:
        sessions.pop(id(sock), None)
        for t in tasks:
            t.cancel()
        await session.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info", ws_max_size=1 << 20)
