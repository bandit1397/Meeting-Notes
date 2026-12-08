"""faster-whisper STT engine."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..audio import add_nvidia_dll_dirs
from .base import Transcript, TranscriptSegment, Word


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    add_nvidia_dll_dirs()
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


def resolve_compute_type(device: str) -> str:
    # Pascal GPUs (GTX 10xx) lack efficient float16, so fall back to plain int8.
    if device == "cuda":
        try:
            import ctranslate2

            if "int8_float16" in ctranslate2.get_supported_compute_types("cuda"):
                return "int8_float16"
        except Exception:
            pass
    return "int8"


class FasterWhisperSTT:
    def __init__(self, model: str = "large-v3-turbo", device: str = "auto", compute_type: str = "auto"):
        from faster_whisper import WhisperModel

        self.device = resolve_device(device)
        self.compute_type = resolve_compute_type(self.device) if compute_type == "auto" else compute_type
        self.model_name = model
        self._model = WhisperModel(model, device=self.device, compute_type=self.compute_type)

    def transcribe(
        self,
        audio: Path | Sequence[float],
        language: str | None = None,
        prompt: str | None = None,
        word_timestamps: bool = True,
        on_progress: Callable[[float], None] | None = None,
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> Transcript:
        src = str(audio) if isinstance(audio, Path) else np.asarray(audio, dtype=np.float32)
        segments, info = self._model.transcribe(
            src,
            language=language,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
        )
        out: list[TranscriptSegment] = []
        for s in segments:  # generator: decoding happens while iterating
            words = [Word(w.start, w.end, w.word, w.probability) for w in (s.words or [])]
            out.append(TranscriptSegment(s.start, s.end, s.text.strip(), words, language=info.language))
            if on_progress and info.duration:
                on_progress(min(s.end / info.duration, 1.0))
        return Transcript(out, language=info.language, duration=info.duration)
