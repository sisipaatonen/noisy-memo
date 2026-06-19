#!/usr/bin/env python3
"""M3 - live memo browser UI.

Runs the full pipeline (capture -> ASR -> rolling transcript -> retrieval) and
serves an auto-scrolling memo page over WebSocket. Open the printed URL in a
browser window next to your meeting.

    python m3.py                         # monitor capture + ./kb_files
    python m3.py --mic                   # in-person mode
    python m3.py --port 8001 --seconds 12 --min-score 0.55

Nothing recorded or written to disk. Ctrl-C to stop.
"""
from __future__ import annotations

import argparse

import uvicorn

from app import transcribe
from app.main import Config, create_app


def main() -> int:
    ap = argparse.ArgumentParser(description="Noisy Memo M3 - live memo browser UI")
    ap.add_argument("--kb", default="kb_files", help="KB folder (default: kb_files)")
    ap.add_argument("--target", help="capture source (default: active sink monitor)")
    ap.add_argument("--mic", action="store_true", help="capture the default mic (in-person)")
    ap.add_argument("--no-vad", action="store_true", help="use fixed windows instead of VAD endpointing")
    ap.add_argument("--seconds", type=float, default=12.0, help="fixed-window size with --no-vad (default 12)")
    ap.add_argument("--max-segment", type=float, default=15.0, help="VAD max segment seconds (default 15)")
    ap.add_argument("--model", default=transcribe.MODEL_SIZE, help="whisper model (default small.en)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0=auto)")
    ap.add_argument("--window", type=float, default=25.0, help="rolling transcript seconds (default 25)")
    ap.add_argument("--k", type=int, default=3, help="snippets per query (default 3)")
    ap.add_argument("--min-score", type=float, default=0.55, help="similarity floor (default 0.55)")
    ap.add_argument("--no-assist", action="store_true", help="disable the LLM assist (pure-local v1 mode)")
    ap.add_argument("--assist-every", type=float, default=12.0,
                    help="min seconds between assist calls (default 12; questions skip the wait)")
    ap.add_argument("--assist-window", type=float, default=60.0,
                    help="transcript seconds of conversation context sent to the LLM (default 60)")
    ap.add_argument("--show-notes", action="store_true",
                    help="also show raw retrieval cards (hidden by default when assist is on)")
    ap.add_argument("--host", default="127.0.0.1", help="bind host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    args = ap.parse_args()

    cfg = Config(
        kb=args.kb, target=args.target, mic=args.mic, vad=not args.no_vad,
        seconds=args.seconds, max_segment=args.max_segment,
        model=args.model, threads=args.threads, window=args.window,
        k=args.k, min_score=args.min_score,
        assist=not args.no_assist, assist_every=args.assist_every,
        assist_window=args.assist_window, show_notes=args.show_notes,
    )
    print(f"[noisy-memo M3] open http://{args.host}:{args.port}  (Ctrl-C to stop)")
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
