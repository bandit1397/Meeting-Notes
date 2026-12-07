"""Engine interfaces.

Every AI component sits behind one of these protocols so models can be swapped
by configuration without touching the pipeline. Audio is 16 kHz mono float32
unless stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

SAMPLE_RATE = 16_000


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float | None = None


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None
    language: str | None = None


@dataclass
class Transcript:
    segments: list[TranscriptSegment]
    language: str | None = None
    duration: float | None = None

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@runtime_checkable
class VAD(Protocol):
    def speech_regions(self, audio: Sequence[float]) -> list[tuple[float, float]]:
        """Return (start_s, end_s) regions that contain speech."""
        ...


@runtime_checkable
class STTEngine(Protocol):
    def transcribe(
        self,
        audio: Path | Sequence[float],
        language: str | None = None,
        prompt: str | None = None,
        word_timestamps: bool = True,
    ) -> Transcript: ...


@runtime_checkable
class Diarizer(Protocol):
    def diarize(self, audio: Path, num_speakers: int | None = None) -> list[SpeakerTurn]: ...


@runtime_checkable
class Translator(Protocol):
    def translate(self, texts: list[str], source_lang: str, target_lang: str) -> list[str]: ...


@runtime_checkable
class Summarizer(Protocol):
    def summarize(self, transcript: Transcript, template: str) -> str:
        """Return meeting notes as Markdown."""
        ...


@runtime_checkable
class TTSEngine(Protocol):
    def synthesize(self, text: str, language: str) -> bytes:
        """Return WAV bytes."""
        ...
