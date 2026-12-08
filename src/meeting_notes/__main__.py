"""Run the web app: python -m meeting_notes [--host 0.0.0.0] [--port 8000]"""

from __future__ import annotations

import argparse
import logging


def main() -> None:
    p = argparse.ArgumentParser(description="Local AI meeting notes")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow phones on Tailscale/LAN")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    print(f"\n  회의록 프로그램: http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}\n")
    uvicorn.run("meeting_notes.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
