#!/usr/bin/env python3
"""M0 - Audio + ASR core (the de-risker).

Capture the output monitor (the meeting's other side), transcribe it with
faster-whisper small.en, and print the live transcript to the console.

    python m0.py                 # capture the active output sink's monitor
    python m0.py --list          # list capture sources and exit
    python m0.py --target NAME   # capture an explicit source (from --list)
    python m0.py --seconds 4     # tune transcription window (default 5s)

Nothing is recorded or written to disk. Ctrl-C to stop.
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading

import numpy as np

from app import audio, transcribe

DEFAULT_CHUNK_SECONDS = 5.0


def _capture_loop(target: str, frames: "queue.Queue[np.ndarray]", stop: threading.Event) -> None:
    for frame in audio.capture(target, stop):
        frames.put(frame)


def main() -> int:
    ap = argparse.ArgumentParser(description="Noisy Memo M0 - live transcription to console")
    ap.add_argument("--target", help="capture source name (default: active sink monitor)")
    ap.add_argument("--mic", action="store_true", help="capture the default mic (in-person mode)")
    ap.add_argument("--list", action="store_true", help="list capture sources and exit")
    ap.add_argument("--seconds", type=float, default=DEFAULT_CHUNK_SECONDS,
                    help="audio window per transcription pass (default 5)")
    ap.add_argument("--model", default=transcribe.MODEL_SIZE,
                    help="whisper model: tiny.en | base.en | small.en (default small.en)")
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads (0 = auto; this laptop has 8 cores)")
    args = ap.parse_args()

    if args.list:
        for name in audio.list_sources():
            print(name)
        return 0

    target = audio.DEFAULT_MIC if args.mic else (args.target or audio.default_monitor())
    print(f"[noisy-memo M0] loading {args.model} (first run downloads weights) ...", file=sys.stderr)
    model = transcribe.load_model(args.model, cpu_threads=args.threads)
    print(f"[noisy-memo M0] capturing: {target}", file=sys.stderr)
    print("[noisy-memo M0] play meeting audio. Ctrl-C to stop.\n", file=sys.stderr)

    frames: "queue.Queue[np.ndarray]" = queue.Queue()
    stop = threading.Event()
    cap = threading.Thread(target=_capture_loop, args=(target, frames, stop), daemon=True)
    cap.start()

    buf: list[np.ndarray] = []
    have = 0
    need = int(audio.SAMPLE_RATE * args.seconds)
    try:
        while True:
            frame = frames.get()
            buf.append(frame)
            have += len(frame)
            if have < need:
                continue
            chunk = np.concatenate(buf)
            buf, have = [], 0
            for text in transcribe.transcribe(model, chunk):
                print(text, flush=True)
    except KeyboardInterrupt:
        print("\n[noisy-memo M0] stopping ...", file=sys.stderr)
    finally:
        stop.set()
        cap.join(timeout=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
