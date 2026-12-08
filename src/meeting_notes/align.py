"""Merge STT output with diarization turns into speaker-attributed utterances."""

from __future__ import annotations

from dataclasses import dataclass

from .engines.base import SpeakerTurn, Transcript, Word

DEFAULT_SPEAKER = "SPEAKER_00"


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str
    language: str | None = None


def speaker_at(start: float, end: float, turns: list[SpeakerTurn]) -> str:
    """Speaker with the largest overlap with [start, end]; nearest turn if none overlaps."""
    if not turns:
        return DEFAULT_SPEAKER
    best, best_overlap = None, 0.0
    for t in turns:
        overlap = min(end, t.end) - max(start, t.start)
        if overlap > best_overlap:
            best, best_overlap = t.speaker, overlap
    if best is not None:
        return best
    mid = (start + end) / 2
    return min(turns, key=lambda t: min(abs(mid - t.start), abs(mid - t.end))).speaker


def assign_speakers(
    transcript: Transcript, turns: list[SpeakerTurn], merge_gap: float = 1.0
) -> list[Utterance]:
    """Label each word with a speaker, split at speaker changes, merge adjacent same-speaker runs."""
    out: list[Utterance] = []
    for seg in transcript.segments:
        units = seg.words or [Word(seg.start, seg.end, seg.text)]
        current: Utterance | None = None
        for w in units:
            spk = speaker_at(w.start, w.end, turns)
            if current and current.speaker == spk and current.language == seg.language:
                current.end = w.end
                current.text += w.text
            else:
                if current:
                    out.append(current)
                current = Utterance(w.start, w.end, spk, w.text, seg.language)
        if current:
            out.append(current)

    merged: list[Utterance] = []
    for u in out:
        u.text = u.text.strip()
        if not u.text:
            continue
        if (
            merged
            and merged[-1].speaker == u.speaker
            and merged[-1].language == u.language
            and u.start - merged[-1].end <= merge_gap
        ):
            merged[-1].end = u.end
            merged[-1].text = f"{merged[-1].text} {u.text}"
        else:
            merged.append(u)
    return merged
