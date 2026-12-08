"""Simulate a live session: stream an audio file to /ws/live at real-time speed and
report caption latency (how long after an utterance ends its final caption arrives).

Usage (server must be running):
    python -m bench.live_sim "bench/data/meeting01.m4a" [--speed 1.0] [--url ws://localhost:8000/ws/live]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import numpy as np
import websockets

from meeting_notes.audio import load_audio


async def run(path: str, url: str, speed: float, language: str, translate_to: str) -> None:
    pcm = (np.clip(load_audio(path), -1, 1) * 32767).astype("<i2")
    lags: list[float] = []
    partials = 0
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "title": "live_sim", "num_speakers": 0,
                                  "language": language, "translate_to": translate_to}))
        while True:
            ev = json.loads(await ws.recv())
            if ev["type"] == "error":
                raise SystemExit(ev["text"])
            if ev["type"] == "ready":
                print(f"model: {ev['model']} on {ev['device']}")
                break
        t0 = time.time()
        chunk = 1600  # 100 ms

        async def sender() -> None:
            for i in range(0, len(pcm), chunk):
                await ws.send(pcm[i : i + chunk].tobytes())
                await asyncio.sleep(max(0.0, t0 + (i + chunk) / 16000 / speed - time.time()))
            await ws.send(json.dumps({"type": "stop"}))

        task = asyncio.create_task(sender())
        async for msg in ws:
            ev = json.loads(msg)
            if ev["type"] == "partial":
                partials += ev["text"] != ""
            elif ev["type"] == "final":
                lag = (time.time() - t0) * speed - ev["end"]
                lags.append(lag)
                print(f"{ev['start']:6.1f}-{ev['end']:6.1f}  lag {lag:4.1f}s  [{ev.get('lang')}] {ev['text']}")
            elif ev["type"] == "translation":
                lag = (time.time() - t0) * speed - ev["start"]
                print(f"{'':13}  → {ev['lang']}: {ev['text']}")
            elif ev["type"] == "saved":
                print(f"saved as meeting {ev['id']}")
                break
        await task
    if lags:
        print(f"\nfinals {len(lags)} · partials {partials} · lag median {statistics.median(lags):.1f}s · max {max(lags):.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio")
    p.add_argument("--url", default="ws://localhost:8000/ws/live")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--language", default="ko", help="ko | auto")
    p.add_argument("--translate", default="", help="target language, e.g. en")
    a = p.parse_args()
    asyncio.run(run(a.audio, a.url, a.speed, a.language, a.translate))


if __name__ == "__main__":
    main()
