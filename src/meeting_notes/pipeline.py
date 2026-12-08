"""Post-meeting processing (pass 2): STT → diarization → speaker alignment → storage.

Jobs run one at a time on a background worker thread; models are loaded once and reused.
"""

from __future__ import annotations

import gc
import logging
import queue
import threading
import traceback

from .align import assign_speakers
from .audio import load_audio
from .config import Settings
from .db import DB

log = logging.getLogger(__name__)


def fmt_ts(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def transcript_text(db: DB, mid: int) -> str:
    names = db.speakers(mid)
    return "\n".join(
        f"[{fmt_ts(s['start_s'])}] {names.get(s['speaker'], s['speaker'])}: {s['text']}" for s in db.segments(mid)
    )


class Processor:
    def __init__(self, settings: Settings, db: DB):
        self.s = settings
        self.db = db
        self._stt = None
        self._diar = None
        self._jobs: queue.Queue[int] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="processor", daemon=True)
        self._thread.start()

    def submit(self, mid: int) -> None:
        self._jobs.put(mid)

    def requeue_unfinished(self) -> None:
        for m in self.db.list_meetings():
            if m["status"] in ("queued", "transcribing", "diarizing"):
                self.db.update_meeting(m["id"], status="queued", progress=0)
                self.submit(m["id"])

    # lazy model loading
    def stt(self):
        if self._stt is None:
            from .engines.whisper_stt import FasterWhisperSTT

            self._stt = FasterWhisperSTT(self.s.final_stt_model, device=self.s.device)
            log.info("STT loaded: %s on %s (%s)", self.s.final_stt_model, self._stt.device, self._stt.compute_type)
        return self._stt

    def diarizer(self):
        if self._diar is None:
            from .engines.sherpa_diarizer import SherpaDiarizer

            self._diar = SherpaDiarizer(
                self.s.model_path(self.s.diar_segmentation_model),
                self.s.model_path(self.s.diar_embedding_model),
                self.s.diar_threshold,
            )
        return self._diar

    def _glossary(self) -> str | None:
        p = self.s.glossary_path
        if p and p.exists():
            terms = [t.strip() for t in p.read_text(encoding="utf-8").splitlines() if t.strip()]
            return ", ".join(terms) or None
        return None

    def _run(self) -> None:
        while True:
            mid = self._jobs.get()
            try:
                self.process(mid)
            except Exception as e:
                log.error("meeting %s failed: %s", mid, traceback.format_exc())
                self.db.update_meeting(mid, status="error", error=str(e))
            if self._jobs.empty():
                # Free GPU memory for live captions (small GPUs can't hold both models)
                self._stt = None
                gc.collect()

    def process(self, mid: int) -> None:
        m = self.db.get_meeting(mid)
        if not m:
            return
        audio = load_audio(m["audio_path"])
        duration = len(audio) / 16_000
        self.db.update_meeting(mid, status="transcribing", progress=0, duration_s=duration, error=None)

        # STT: 0–80% of progress
        stt = self.stt()
        transcript = stt.transcribe(
            audio,
            language=self.s.language,
            prompt=self._glossary(),
            on_progress=lambda p: self.db.update_meeting(mid, progress=round(p * 0.8, 3)),
        )

        # Diarization: 80–100%
        self.db.update_meeting(mid, status="diarizing", progress=0.8)
        num = m["num_speakers"]
        if num == 1:
            turns = []
        else:
            try:
                turns = self.diarizer().diarize(audio, num_speakers=num)
            except FileNotFoundError as e:
                log.warning("diarization skipped: %s", e)
                turns = []

        utterances = assign_speakers(transcript, turns)
        self.db.replace_segments(mid, utterances)
        self.db.update_meeting(mid, status="done", progress=1.0, stt_model=stt.model_name)
