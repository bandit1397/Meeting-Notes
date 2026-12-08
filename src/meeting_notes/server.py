"""FastAPI web server."""

from __future__ import annotations

import re
import shutil
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import get_settings
from .db import DB
from .engines.ollama_summarizer import OllamaSummarizer, OllamaUnavailable
from .pipeline import Processor, fmt_ts, transcript_text

WEB_DIR = Path(__file__).parent / "web"
settings = get_settings()
db = DB(settings.data_dir / "meetings.db")
audio_dir = settings.data_dir / "audio"
summarizer = OllamaSummarizer(settings.llm_model, settings.ollama_url)
processor: Processor | None = None
_summarizing: set[int] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor
    audio_dir.mkdir(parents=True, exist_ok=True)
    processor = Processor(settings, db)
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
        "language": settings.language,
        "ollama": summarizer.available(),
        "llm_model": settings.llm_model,
        "diarization": settings.model_path(settings.diar_segmentation_model).exists(),
    }


@app.get("/api/meetings")
def list_meetings() -> list[dict]:
    return db.list_meetings()


@app.post("/api/meetings")
async def create_meeting(
    file: UploadFile = File(...),
    title: str = Form(""),
    num_speakers: int = Form(0),
) -> dict:
    suffix = Path(file.filename or "audio.webm").suffix.lower() or ".webm"
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
        suffix = ".bin"
    name = f"{datetime.now():%Y%m%d_%H%M%S}_{threading.get_ident() % 10000}{suffix}"
    dest = audio_dir / name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    title = title.strip() or Path(file.filename or "회의").stem or "회의"
    mid = db.create_meeting(title, str(dest), num_speakers or None)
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
    return m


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
def export_md(mid: int) -> PlainTextResponse:
    m = _meeting_or_404(mid)
    names = db.speakers(mid)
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
    filename = re.sub(r'[\\/:*?"<>|]', "_", m["title"]) + ".md"
    return PlainTextResponse(
        "\n".join(lines) + "\n",
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{_quote(filename)}"},
    )


def _quote(s: str) -> str:
    from urllib.parse import quote

    return quote(s)
