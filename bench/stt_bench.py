"""STT benchmark: CER and real-time factor per faster-whisper model.

Usage:
    python -m bench.stt_bench --models small large-v3-turbo --device auto
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from datetime import datetime
from pathlib import Path

from meeting_notes.eval import cer

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm"}
EXTERNAL_SERVICES = ("tiro", "clova")
ROOT = Path(__file__).parent


def find_samples(data_dir: Path) -> list[tuple[Path, str | None]]:
    """Audio files with their reference text (None if missing: speed only, no CER)."""
    samples: list[tuple[Path, str | None]] = []
    for audio in sorted(data_dir.iterdir()):
        if audio.suffix.lower() not in AUDIO_EXTS:
            continue
        ref = audio.with_suffix(".txt")
        if ref.exists():
            samples.append((audio, ref.read_text(encoding="utf-8")))
        else:
            print(f"[warn] no reference text for {audio.name}: measuring speed only", file=sys.stderr)
            samples.append((audio, None))
    return samples


def add_nvidia_dll_dirs() -> None:
    """On Windows, expose CUDA DLLs from pip packages (nvidia-cublas-cu12, nvidia-cudnn-cu12)."""
    if sys.platform != "win32":
        return
    import os
    import site

    for sp in site.getsitepackages():
        for bin_dir in Path(sp).glob("nvidia/*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


def resolve_compute_type(device: str, compute_type: str) -> str:
    if compute_type != "auto":
        return compute_type
    # int8 variants fit small GPUs (e.g. 2 GB) and are fast on CPU.
    # Pascal GPUs (GTX 10xx) lack efficient float16, so fall back to plain int8.
    if device == "cuda":
        try:
            import ctranslate2

            if "int8_float16" in ctranslate2.get_supported_compute_types("cuda"):
                return "int8_float16"
        except Exception:
            pass
    return "int8"


def external_rows(audio: Path, ref: str | None) -> list[dict]:
    rows: list[dict] = []
    if ref is None:
        return rows
    for service in EXTERNAL_SERVICES:
        hyp_file = audio.with_name(f"{audio.stem}.{service}.txt")
        if hyp_file.exists():
            rows.append(
                {
                    "model": service,
                    "device": "cloud",
                    "compute_type": "",
                    "vad": "",
                    "sample": audio.name,
                    "audio_s": "",
                    "load_s": "",
                    "proc_s": "",
                    "rtf": "",
                    "cer": round(cer(ref, hyp_file.read_text(encoding="utf-8")), 4),
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["small", "large-v3-turbo"])
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--compute-type", default="auto")
    p.add_argument("--language", default="ko")
    p.add_argument("--no-vad", action="store_true")
    p.add_argument("--prompt", type=Path, help="text file used as initial_prompt (glossary)")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("faster-whisper is not installed: run `uv sync --extra stt`", file=sys.stderr)
        return 2

    samples = find_samples(args.data)
    if not samples:
        print(f"No samples in {args.data}. See bench/README.md.", file=sys.stderr)
        return 1

    add_nvidia_dll_dirs()
    device = resolve_device(args.device)
    compute_type = resolve_compute_type(device, args.compute_type)
    prompt = args.prompt.read_text(encoding="utf-8").strip() if args.prompt else None
    use_vad = not args.no_vad

    rows: list[dict] = []
    for audio, ref in samples:
        rows.extend(external_rows(audio, ref))

    for model_name in args.models:
        print(f"\n== {model_name} ({device}, {compute_type}, vad={use_vad}) ==")
        t0 = time.perf_counter()
        try:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
        except Exception as e:  # e.g. out of GPU memory
            print(f"[fail] load {model_name}: {e}", file=sys.stderr)
            continue
        load_s = time.perf_counter() - t0

        for audio, ref in samples:
            t1 = time.perf_counter()
            try:
                segments, info = model.transcribe(
                    str(audio),
                    language=args.language,
                    vad_filter=use_vad,
                    condition_on_previous_text=False,
                    initial_prompt=prompt,
                    beam_size=5,
                )
                hyp = " ".join(s.text.strip() for s in segments)  # generator: decoding happens here
            except Exception as e:
                print(f"[fail] {model_name} / {audio.name}: {e}", file=sys.stderr)
                continue
            proc_s = time.perf_counter() - t1
            score = cer(ref, hyp) if ref is not None else None
            rtf = proc_s / info.duration if info.duration else float("nan")
            cer_str = f"{score:.3f}" if score is not None else "n/a"
            print(f"  {audio.name}: CER={cer_str}  RTF={rtf:.2f}  ({proc_s:.1f}s / {info.duration:.1f}s)")

            hyp_dir = args.out / "transcripts"
            hyp_dir.mkdir(parents=True, exist_ok=True)
            (hyp_dir / f"{audio.stem}.{model_name}.txt").write_text(hyp, encoding="utf-8")

            rows.append(
                {
                    "model": model_name,
                    "device": device,
                    "compute_type": compute_type,
                    "vad": use_vad,
                    "sample": audio.name,
                    "audio_s": round(info.duration, 1),
                    "load_s": round(load_s, 1),
                    "proc_s": round(proc_s, 1),
                    "rtf": round(rtf, 3),
                    "cer": round(score, 4) if score is not None else "",
                }
            )

        del model
        gc.collect()

    if not rows:
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"stt_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with out_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
