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
    language: str = field(default_factory=lambda: _env("LANGUAGE", "ko"))
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))  # auto | cuda | cpu

    # Pass 1 (live): fast, lower accuracy
    live_stt_model: str = field(default_factory=lambda: _env("LIVE_STT_MODEL", "small"))
    # Pass 2 (after meeting): accuracy first
    final_stt_model: str = field(default_factory=lambda: _env("FINAL_STT_MODEL", "large-v3"))

    diarization_model: str = field(
        default_factory=lambda: _env("DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1")
    )
    translation_model: str = field(
        default_factory=lambda: _env("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")
    )
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen3:4b"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://127.0.0.1:11434"))

    # Optional domain vocabulary file (one term per line) used as STT prompt/hotwords
    glossary_path: Path | None = field(
        default_factory=lambda: Path(p) if (p := _env("GLOSSARY", "")) else None
    )


def get_settings() -> Settings:
    return Settings()
