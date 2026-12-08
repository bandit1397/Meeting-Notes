"""Post-meeting processing (pass 2): STT → diarization → speaker alignment → storage.

Jobs (processing, translation) run one at a time on a background worker thread.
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
from .engines.nllb_translator import NllbTranslator, guess_lang, target_for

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
    def __init__(self, settings: Settings, db: DB, translator: NllbTranslator):
        self.s = settings
        self.db = db
        self.translator = translator
        self._stt = None
        self._diar = None
        self._jobs: queue.Queue[tuple] = queue.Queue()
        self.translating: dict[int, str] = {}  # meeting id → target language in progress
        self._thread = threading.Thread(target=self._run, name="processor", daemon=True)
        self._thread.start()

    def submit(self, mid: int) -> None:
        self._jobs.put(("process", mid))

    def submit_translation(self, mid: int, target: str) -> None:
        self.translating[mid] = target
        self._jobs.put(("translate", mid, target))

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
            job = self._jobs.get()
            kind, mid = job[0], job[1]
            try:
                if kind == "process":
                    self.process(mid)
                else:
                    self.translate_meeting(mid, job[2])
            except Exception as e:
                log.error("%s %s failed: %s", kind, mid, traceback.format_exc())
                if kind == "process":
                    self.db.update_meeting(mid, status="error", error=str(e))
            finally:
                if kind == "translate":
                    self.translating.pop(mid, None)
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
        language = m["language"] or self.s.language
        language = None if language == "auto" else language

        # STT: 0–80% of progress
        stt = self.stt()
        progress = lambda p: self.db.update_meeting(mid, progress=round(p * 0.8, 3))  # noqa: E731
        if language is None:
            transcript = stt.transcribe_multilingual(audio, prompt=self._glossary(), on_progress=progress)
        else:
            transcript = stt.transcribe(audio, language=language, prompt=self._glossary(), on_progress=progress)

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
        langs = [language or u.language or guess_lang(u.text, transcript.language) for u in utterances]
        self.db.replace_segments(mid, utterances, langs)
        self.db.update_meeting(mid, status="done", progress=1.0, stt_model=stt.model_name)
        if m["translate_to"]:
            self.submit_translation(mid, m["translate_to"])

    def translate_meeting(self, mid: int, translate_to: str) -> None:
        """Translate every segment not already in the target language. A two-way pair
        ("ko<>en") translates each segment into the other language; results are stored
        under the translate_to key."""
        self.db.update_meeting(mid, translate_to=translate_to)
        groups: dict[tuple[str, str], list[dict]] = {}
        for seg in self.db.segments(mid):
            src = seg["language"] or guess_lang(seg["text"], self.s.language) or self.s.language
            target = target_for(src, translate_to)
            if target:
                groups.setdefault((src, target), []).append(seg)
        for (src, target), segs in groups.items():
            texts = self.translator.translate([s["text"] for s in segs], src, target)
            self.db.save_translations(translate_to, [(s["id"], t) for s, t in zip(segs, texts)])
