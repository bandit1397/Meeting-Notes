"""Audio loading and runtime helpers."""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000

_dll_dirs_added = False


def add_nvidia_dll_dirs() -> None:
    """On Windows, expose CUDA DLLs from pip packages (nvidia-cublas-cu12, nvidia-cudnn-cu12)."""
    global _dll_dirs_added
    if _dll_dirs_added or sys.platform != "win32":
        return
    for sp in site.getsitepackages():
        for bin_dir in Path(sp).glob("nvidia/*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
    _dll_dirs_added = True


def load_audio(path: str | Path) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32."""
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)
