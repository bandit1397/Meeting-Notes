"""Application settings. Values can be overridden with MN_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"MN_{name}", default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")))
    models_dir: Path = field(default_factory=lambda: Path(_env("MODELS_DIR", r"D:\models")))
    language: str = field(default_factory=lambda: _env("LANGUAGE", "ko"))
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))  # auto | cuda | cpu

    # Pass 1 (live): fast, lower accuracy
    live_stt_model: str = field(default_factory=lambda: _env("LIVE_STT_MODEL", "small"))
    live_device: str = field(default_factory=lambda: _env("LIVE_DEVICE", "auto"))
    # Pass 2 (after meeting): accuracy first. large-v3-turbo won the first benchmark (docs/BENCHMARKS.md)
    final_stt_model: str = field(default_factory=lambda: _env("FINAL_STT_MODEL", "large-v3-turbo"))

    # Speaker diarization (sherpa-onnx: pyannote segmentation + speaker embedding, ONNX, no torch)
    diar_segmentation_model: str = field(
        default_factory=lambda: _env(
            "DIAR_SEGMENTATION", "diarization/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
        )
    )
    diar_embedding_model: str = field(
        default_factory=lambda: _env(
            "DIAR_EMBEDDING", "diarization/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
        )
    )
    diar_threshold: float = field(default_factory=lambda: float(_env("DIAR_THRESHOLD", "0.5")))

    # NLLB-200 converted for CTranslate2. Larger/better: OpenNMT/nllb-200-distilled-1.3B-ct2-int8
    translation_model: str = field(
        default_factory=lambda: _env("TRANSLATION_MODEL", "JustFrederik/nllb-200-distilled-600M-ct2-int8")
    )
    translation_device: str = field(default_factory=lambda: _env("TRANSLATION_DEVICE", "cpu"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen3:4b"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://127.0.0.1:11434"))

    # Optional domain vocabulary file (one term per line) used as STT prompt/hotwords
    glossary_path: Path | None = field(
        default_factory=lambda: Path(p) if (p := _env("GLOSSARY", "")) else None
    )

    def model_path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.models_dir / p


def get_settings() -> Settings:
    return Settings()
