"""Speaker diarization with sherpa-onnx (pyannote segmentation 3.0 + speaker embedding, ONNX).

No PyTorch and no Hugging Face token needed. Runs on CPU.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .base import SpeakerTurn


class SherpaDiarizer:
    def __init__(self, segmentation_model: Path, embedding_model: Path, threshold: float = 0.5):
        import sherpa_onnx

        for p in (segmentation_model, embedding_model):
            if not Path(p).exists():
                raise FileNotFoundError(f"diarization model not found: {p}")
        self._sherpa = sherpa_onnx
        self._seg = str(segmentation_model)
        self._emb = str(embedding_model)
        self.threshold = threshold
        self._threads = max(1, (os.cpu_count() or 2) - 1)

    def _build(self, num_speakers: int | None):
        so = self._sherpa
        config = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=self._seg),
                num_threads=self._threads,
            ),
            embedding=so.SpeakerEmbeddingExtractorConfig(model=self._emb, num_threads=self._threads),
            clustering=so.FastClusteringConfig(
                num_clusters=num_speakers if num_speakers else -1,
                threshold=self.threshold,
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise RuntimeError("invalid sherpa-onnx diarization config")
        return so.OfflineSpeakerDiarization(config)

    def diarize(self, audio: np.ndarray, num_speakers: int | None = None) -> list[SpeakerTurn]:
        sd = self._build(num_speakers)
        result = sd.process(np.asarray(audio, dtype=np.float32)).sort_by_start_time()
        turns = [(r.start, r.end, r.speaker) for r in result]
        if not num_speakers:
            turns = drop_minor_speakers(turns)
        return relabel(turns)


def drop_minor_speakers(turns: list[tuple[float, float, int]], min_total: float = 2.0) -> list[tuple[float, float, int]]:
    """Auto mode can create a spurious speaker from a short blip; give its turns to a neighbouring speaker."""
    totals: dict[int, float] = {}
    for s, e, spk in turns:
        totals[spk] = totals.get(spk, 0.0) + (e - s)
    minor = {spk for spk, t in totals.items() if t < min_total}
    if not minor or len(minor) == len(totals):
        return turns
    out = list(turns)
    for i, (s, e, spk) in enumerate(out):
        if spk in minor:
            prev = next((out[j][2] for j in range(i - 1, -1, -1) if out[j][2] not in minor), None)
            nxt = next((out[j][2] for j in range(i + 1, len(out)) if out[j][2] not in minor), None)
            out[i] = (s, e, prev if prev is not None else nxt)
    return out


def relabel(turns: list[tuple[float, float, int]]) -> list[SpeakerTurn]:
    """SPEAKER_00, SPEAKER_01, ... in order of first appearance."""
    ids: dict[int, int] = {}
    return [SpeakerTurn(s, e, f"SPEAKER_{ids.setdefault(spk, len(ids)):02d}") for s, e, spk in turns]
