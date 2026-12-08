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
        """language=None → auto-detect (per segment for long audio)."""
        src = str(audio) if isinstance(audio, Path) else np.asarray(audio, dtype=np.float32)
        segments, info = self._model.transcribe(
            src,
            language=language,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
            multilingual=language is None,
        )
        out: list[TranscriptSegment] = []
        for s in segments:  # generator: decoding happens while iterating
            words = [Word(w.start, w.end, w.word, w.probability) for w in (s.words or [])]
            out.append(TranscriptSegment(s.start, s.end, s.text.strip(), words, language=info.language))
            if on_progress and info.duration:
                on_progress(min(s.end / info.duration, 1.0))
        return Transcript(out, language=info.language, duration=info.duration)

    def transcribe_multilingual(
        self,
        audio: Sequence[float],
        prompt: str | None = None,
        on_progress: Callable[[float], None] | None = None,
        min_confidence: float = 0.5,
        max_span_s: float = 28.0,
    ) -> Transcript:
        """Mixed-language audio. Whisper picks one language per 30 s window and drops the rest, so:
        1) detect the language of each pause-delimited speech region,
        2) group consecutive same-language regions into spans (≤ max_span_s) to keep context,
        3) transcribe each span with its language forced."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        sr = 16_000
        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / sr
        regions = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=200))

        # 1) language per region; unclear short regions ("네", "OK") inherit the previous language
        labeled: list[tuple[int, int, str]] = []
        prev: str | None = None
        for r in regions:
            lang, prob, _ = self._model.detect_language(audio[r["start"] : r["end"]])
            if prob < min_confidence and prev:
                lang = prev
            labeled.append((r["start"], r["end"], lang))
            prev = lang

        # 2) spans of consecutive same-language regions
        spans: list[list] = []
        for a, b, lang in labeled:
            if spans and spans[-1][2] == lang and (b - spans[-1][0]) / sr <= max_span_s:
                spans[-1][1] = b
            else:
                spans.append([a, b, lang])

        # 3) transcribe each span in its language
        out: list[TranscriptSegment] = []
        for a, b, lang in spans:
            offset = a / sr
            segments, _ = self._model.transcribe(
                audio[a:b], language=lang, vad_filter=True, condition_on_previous_text=False,
                initial_prompt=prompt, word_timestamps=True, beam_size=5,
            )
            for seg in segments:
                if not seg.text.strip():
                    continue
                words = [Word(w.start + offset, w.end + offset, w.word, w.probability) for w in (seg.words or [])]
                out.append(TranscriptSegment(seg.start + offset, seg.end + offset, seg.text.strip(), words, language=lang))
            if on_progress and duration:
                on_progress(min(b / sr / duration, 1.0))
        langs = [x.language for x in out if x.language]
        main = max(set(langs), key=langs.count) if langs else None
        return Transcript(out, language=main, duration=duration)
