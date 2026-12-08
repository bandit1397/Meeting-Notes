"""FastAPI web server."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import get_settings
from .db import DB
from .engines.nllb_translator import NLLB_CODES, NllbTranslator, guess_lang, is_valid_target, target_for
from .engines.ollama_summarizer import OllamaSummarizer, OllamaUnavailable
from .live import LiveModel, LiveTranscriber
from .pipeline import Processor, fmt_ts, transcript_text

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
settings = get_settings()
db = DB(settings.data_dir / "meetings.db")
audio_dir = settings.data_dir / "audio"
summarizer = OllamaSummarizer(settings.llm_model, settings.ollama_url)
translator = NllbTranslator(settings.translation_model, settings.translation_device)
processor: Processor | None = None
live_model = LiveModel(settings.live_stt_model, settings.live_device)
_summarizing: set[int] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor
    audio_dir.mkdir(parents=True, exist_ok=True)
    processor = Processor(settings, db, translator)
    processor.requeue_unfinished()
    yield


app = FastAPI(title="Meeting Notes", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def _meeting_or_404(mid: int) -> dict:
    m = db.get_meeting(mid)
    if not m:
        raise HTTPException(404, "회의를 찾을 수 없습니다")
    return m


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict:
    return {
        "stt_model": settings.final_stt_model,
        "live_model": settings.live_stt_model,
        "language": settings.language,
        "ollama": summarizer.available(),
        "llm_model": settings.llm_model,
        "diarization": settings.model_path(settings.diar_segmentation_model).exists(),
        "translation_model": settings.translation_model,
        "languages": sorted(NLLB_CODES),
    }


def _lang_param(value: str, allow_auto: bool = False) -> str | None:
    value = (value or "").strip()
    if not value:
        return None
    if value == "auto" and allow_auto:
        return value
    if not allow_auto and is_valid_target(value):  # translation target: language or "ko<>en" pair
        return value
    if value not in NLLB_CODES:
        raise HTTPException(400, f"지원하지 않는 언어: {value}")
    return value


@app.get("/api/meetings")
def list_meetings() -> list[dict]:
    return db.list_meetings()


@app.post("/api/meetings")
async def create_meeting(
    file: UploadFile = File(...),
    title: str = Form(""),
    num_speakers: int = Form(0),
    language: str = Form(""),
    translate_to: str = Form(""),
) -> dict:
    suffix = Path(file.filename or "audio.webm").suffix.lower() or ".webm"
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
        suffix = ".bin"
    name = f"{datetime.now():%Y%m%d_%H%M%S}_{threading.get_ident() % 10000}{suffix}"
    dest = audio_dir / name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    title = title.strip() or Path(file.filename or "회의").stem or "회의"
    mid = db.create_meeting(
        title, str(dest), num_speakers or None, _lang_param(language, True), _lang_param(translate_to)
    )
    assert processor is not None
    processor.submit(mid)
    return {"id": mid}


@app.get("/api/meetings/{mid}")
def get_meeting(mid: int) -> dict:
    m = _meeting_or_404(mid)
    m.pop("audio_path", None)
    m["segments"] = db.segments(mid)
    m["speakers"] = db.speakers(mid)
    m["summarizing"] = mid in _summarizing
    m["translations"] = db.translations(mid)
    m["translating"] = processor.translating.get(mid) if processor else None
    return m


class TranslateBody(BaseModel):
    target: str


@app.post("/api/meetings/{mid}/translate")
def translate_meeting(mid: int, body: TranslateBody) -> dict:
    m = _meeting_or_404(mid)
    if m["status"] != "done":
        raise HTTPException(409, "녹취록 처리가 끝난 뒤 번역할 수 있습니다")
    target = _lang_param(body.target)
    assert processor is not None and target
    if processor.translating.get(mid) != target:
        processor.submit_translation(mid, target)
    return {"ok": True}


@app.delete("/api/meetings/{mid}")
def delete_meeting(mid: int) -> dict:
    m = _meeting_or_404(mid)
    if m["status"] not in ("done", "error"):
        raise HTTPException(409, "처리 중인 회의는 삭제할 수 없습니다")
    db.delete_meeting(mid)
    Path(m["audio_path"]).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/meetings/{mid}/audio")
def meeting_audio(mid: int) -> FileResponse:
    m = _meeting_or_404(mid)
    return FileResponse(m["audio_path"])


class MeetingPatch(BaseModel):
    title: str | None = None


@app.patch("/api/meetings/{mid}")
def patch_meeting(mid: int, body: MeetingPatch) -> dict:
    _meeting_or_404(mid)
    if body.title is not None and body.title.strip():
        db.update_meeting(mid, title=body.title.strip())
    return {"ok": True}


class SpeakerPatch(BaseModel):
    name: str


@app.patch("/api/meetings/{mid}/speakers/{label}")
def rename_speaker(mid: int, label: str, body: SpeakerPatch) -> dict:
    _meeting_or_404(mid)
    db.rename_speaker(mid, label, body.name.strip() or label)
    return {"ok": True}


class SegmentPatch(BaseModel):
    text: str | None = None
    speaker: str | None = None


@app.patch("/api/meetings/{mid}/segments/{sid}")
def patch_segment(mid: int, sid: int, body: SegmentPatch) -> dict:
    _meeting_or_404(mid)
    db.update_segment(mid, sid, text=body.text, speaker=body.speaker)
    return {"ok": True}


@app.post("/api/meetings/{mid}/summary")
def summarize(mid: int) -> dict:
    m = _meeting_or_404(mid)
    if m["status"] != "done":
        raise HTTPException(409, "녹취록 처리가 끝난 뒤 요약할 수 있습니다")
    if not summarizer.available():
        raise HTTPException(503, "Ollama가 실행 중이 아닙니다. Ollama를 설치하고 모델을 받으세요.")
    if mid in _summarizing:
        return {"ok": True}
    _summarizing.add(mid)

    def work() -> None:
        try:
            md = summarizer.summarize_text(transcript_text(db, mid))
            db.update_meeting(mid, summary_md=md)
        except OllamaUnavailable as e:
            db.update_meeting(mid, summary_md=f"> 요약 실패: {e}")
        finally:
            _summarizing.discard(mid)

    threading.Thread(target=work, daemon=True).start()
    return {"ok": True}


@app.get("/api/meetings/{mid}/export.md", response_class=PlainTextResponse)
def export_md(mid: int, lang: str = "") -> PlainTextResponse:
    m = _meeting_or_404(mid)
    names = db.speakers(mid)
    tr = db.translations(mid).get(lang, {}) if lang else {}
    lines = [f"# {m['title']}", "", f"- 일시: {m['created_at']}"]
    if m["duration_s"]:
        lines.append(f"- 길이: {fmt_ts(m['duration_s'])}")
    if names:
        lines.append(f"- 참석자: {', '.join(names.values())}")
    if m["summary_md"]:
        lines += ["", "## AI 요약", "", m["summary_md"]]
    lines += ["", "## 녹취록", ""]
    for s in db.segments(mid):
        lines.append(f"**[{fmt_ts(s['start_s'])}] {names.get(s['speaker'], s['speaker'])}**: {s['text']}  ")
        if s["id"] in tr:
            lines.append(f"  ↳ _{tr[s['id']]}_  ")
    filename = re.sub(r'[\\/:*?"<>|]', "_", m["title"]) + ".md"
    return PlainTextResponse(
        "\n".join(lines) + "\n",
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{_quote(filename)}"},
    )


def _quote(s: str) -> str:
    from urllib.parse import quote

    return quote(s)


@app.websocket("/ws/live")
async def live(ws: WebSocket) -> None:
    """Live captions. Client sends {"type":"start",...} JSON, then binary 16 kHz int16 PCM,
    then {"type":"stop"}. Server sends partial/final captions, then {"type":"saved","id":...}."""
    await ws.accept()
    loop = asyncio.get_running_loop()
    try:
        start = json.loads(await ws.receive_text())
    except (WebSocketDisconnect, ValueError):
        return
    title = str(start.get("title") or "").strip() or f"실시간 회의 {datetime.now():%m-%d %H:%M}"
    num_speakers = int(start.get("num_speakers") or 0) or None
    try:
        language = _lang_param(str(start.get("language") or settings.language), True)
        translate_to = _lang_param(str(start.get("translate_to") or ""))
    except HTTPException as e:
        await ws.send_json({"type": "error", "text": e.detail})
        await ws.close()
        return
    stt_lang = None if language == "auto" else language
    wav = audio_dir / f"{datetime.now():%Y%m%d_%H%M%S}_live.wav"

    await ws.send_json({"type": "status", "text": "자막 모델 준비 중…"})
    assert processor is not None
    try:
        tr = await loop.run_in_executor(
            None, lambda: LiveTranscriber(live_model, wav, stt_lang, processor._glossary())
        )
        if translate_to:
            await loop.run_in_executor(None, translator._load)
    except Exception as e:
        log.exception("live start failed")
        await ws.send_json({"type": "error", "text": f"자막 모델을 불러오지 못했습니다: {e}"})
        await ws.close()
        return
    await ws.send_json({"type": "ready", "device": tr.stt.device, "model": tr.stt.model_name})

    stopping = asyncio.Event()

    async def receiver() -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    tr.add_pcm16(msg["bytes"])
                elif msg.get("text") and json.loads(msg["text"]).get("type") == "stop":
                    break
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        stopping.set()

    async def send(events: list[dict]) -> None:
        for ev in events:
            try:
                await ws.send_json(ev)
            except Exception:
                return

    pending: set[asyncio.Task] = set()

    async def translate_final(ev: dict) -> None:
        src = guess_lang(ev["text"], ev.get("lang") or stt_lang) or stt_lang or "ko"
        target = target_for(src, translate_to) if translate_to else None
        if not target or src not in NLLB_CODES:
            return
        try:
            text = (await loop.run_in_executor(None, translator.translate, [ev["text"]], src, target))[0]
        except Exception as e:
            log.warning("live translation failed: %s", e)
            return
        await send([{"type": "translation", "start": ev["start"], "lang": target, "text": text}])

    async def emit(events: list[dict]) -> None:
        await send(events)
        for ev in events:
            if ev["type"] == "final" and translate_to:
                t = asyncio.create_task(translate_final(ev))
                pending.add(t)
                t.add_done_callback(pending.discard)

    recv_task = asyncio.create_task(receiver())
    try:
        while not stopping.is_set():
            events = await loop.run_in_executor(None, tr.step)
            await emit(events)
            try:
                await asyncio.wait_for(stopping.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                pass
        await emit(await loop.run_in_executor(None, lambda: tr.step(flush=True)))
        if pending:
            await asyncio.wait(pending, timeout=10)
    finally:
        recv_task.cancel()
        await loop.run_in_executor(None, tr.close)

    if tr.duration < 1.0:
        wav.unlink(missing_ok=True)
        await send([{"type": "saved", "id": None}])
        return
    mid = db.create_meeting(title, str(wav), num_speakers, language, translate_to)
    processor.submit(mid)
    await send([{"type": "saved", "id": mid}])
    try:
        await ws.close()
    except Exception:
        pass
