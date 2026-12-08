"""Live captions (pass 1): utterance-level streaming STT.

Audio arrives as 16 kHz mono int16 PCM. Silero VAD finds speech in the pending
buffer; when a pause follows speech (or the utterance gets too long) the
utterance is transcribed and emitted as a final caption. While someone is still
talking, the in-progress utterance is transcribed periodically as a partial.
The raw audio is written to a WAV file for the accurate post-meeting pass.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
import wave
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE

log = logging.getLogger(__name__)


class LiveModel:
    """Shared live STT model: loaded while any live session is open, released after."""

    def __init__(self, model: str, device: str):
        self.model_name = model
        self.device = device
        self._stt = None
        self._users = 0
        self._lock = threading.Lock()      # guards load/unload
        self.infer_lock = threading.Lock()  # one inference at a time (small GPU)

    def acquire(self):
        with self._lock:
            if self._stt is None:
                from .engines.whisper_stt import FasterWhisperSTT

                try:
                    self._stt = FasterWhisperSTT(self.model_name, device=self.device)
                except Exception as e:  # e.g. GPU out of memory → CPU
                    if self.device == "cpu":
                        raise
                    log.warning("live model on %s failed (%s), falling back to CPU", self.device, e)
                    self._stt = FasterWhisperSTT(self.model_name, device="cpu")
                log.info("live STT loaded: %s on %s", self.model_name, self._stt.device)
            self._users += 1
            return self._stt

    def release(self) -> None:
        with self._lock:
            self._users -= 1
            if self._users <= 0:
                self._users = 0
                self._stt = None
                gc.collect()
                log.info("live STT released")


class LiveTranscriber:
    def __init__(
        self,
        model: LiveModel,
        wav_path: Path,
        language: str | None = "ko",  # None → detect per utterance
        prompt: str | None = None,
        pause_s: float = 0.5,
        max_utterance_s: float = 8.0,
        partial_every_s: float = 1.0,
    ):
        from faster_whisper.vad import VadOptions

        self.model = model
        self.stt = model.acquire()
        self.language = language
        self.prompt = prompt
        self.pause_s = pause_s
        self.max_utt = max_utterance_s
        self.partial_every = partial_every_s
        self.vad_options = VadOptions(threshold=0.5, min_silence_duration_ms=300, speech_pad_ms=150)

        self._buf = np.zeros(0, dtype=np.float32)  # pending audio not yet finalized
        self._offset = 0                            # sample index of _buf[0] since start
        self._lock = threading.Lock()
        self._partial_at = 0                        # buffer length at last partial
        self._last_partial = ""
        self.finals: list[dict] = []

        wav_path.parent.mkdir(parents=True, exist_ok=True)
        self.wav_path = wav_path
        self._wav = wave.open(str(wav_path), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(SAMPLE_RATE)
        self._closed = False

    @property
    def duration(self) -> float:
        return (self._offset + len(self._buf)) / SAMPLE_RATE

    def add_pcm16(self, data: bytes) -> None:
        if self._closed or not data:
            return
        if len(data) % 2:
            data = data[:-1]
        self._wav.writeframes(data)
        chunk = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            self._buf = np.concatenate([self._buf, chunk])

    def _drop(self, n: int) -> None:
        with self._lock:
            self._buf = self._buf[n:]
            self._offset += n
        self._partial_at = 0
        self._last_partial = ""

    def _transcribe(self, audio: np.ndarray) -> tuple[str, str | None]:
        with self.model.infer_lock:
            t = self.stt.transcribe(
                audio,
                language=self.language,
                prompt=self.prompt,
                word_timestamps=False,
                beam_size=1,
                vad_filter=False,
            )
        return t.text.strip(), t.language

    def step(self, flush: bool = False) -> list[dict]:
        """Process pending audio; return caption events."""
        from faster_whisper.vad import get_speech_timestamps

        with self._lock:
            audio = self._buf.copy()
            offset = self._offset
        n = len(audio)
        if n < SAMPLE_RATE * 0.3 and not flush:
            return []

        speech = get_speech_timestamps(audio, self.vad_options) if n else []
        if not speech:
            # silence: keep only the last 0.5 s so the buffer stays small
            keep = int(SAMPLE_RATE * 0.5)
            if n > keep:
                self._drop(n - keep)
            if self._last_partial:
                self._last_partial = ""
                return [{"type": "partial", "text": ""}]
            return []

        first, last_end = speech[0]["start"], speech[-1]["end"]
        pause = (n - last_end) / SAMPLE_RATE
        length = (last_end - first) / SAMPLE_RATE
        events: list[dict] = []

        if not flush and pause < self.pause_s and length >= self.max_utt and len(speech) > 1:
            # Long continuous talk: cut at the last short pause, keep the ongoing region pending
            last_end = speech[-2]["end"]
            pause = self.pause_s
        if flush or pause >= self.pause_s or length >= self.max_utt:
            t0 = time.perf_counter()
            text, lang = self._transcribe(audio[first:last_end])
            self._drop(last_end)
            if text:
                ev = {
                    "type": "final",
                    "lang": lang,
                    "start": round((offset + first) / SAMPLE_RATE, 2),
                    "end": round((offset + last_end) / SAMPLE_RATE, 2),
                    "text": text,
                    "latency": round(time.perf_counter() - t0, 2),
                }
                self.finals.append(ev)
                events.append(ev)
            events.append({"type": "partial", "text": ""})
        elif n - self._partial_at >= SAMPLE_RATE * self.partial_every:
            self._partial_at = n
            text, _ = self._transcribe(audio[first:])
            if text and text != self._last_partial:
                self._last_partial = text
                events.append({"type": "partial", "text": text})
        return events

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._wav.close()
        self.model.release()
