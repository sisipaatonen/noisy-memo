#!/usr/bin/env python3
"""M2 - wire transcript -> continuous retrieval. Live memo to the console.

Capture meeting audio, transcribe it, keep a rolling transcript window, and as
the conversation moves print KB snippets that match what's being said. Audio is
segmented on end-of-speech (VAD) by default; --no-vad uses fixed windows.

    python m2.py                          # monitor capture + ./kb_files
    python m2.py --mic                    # in-person mode
    python m2.py --no-vad --seconds 12    # fixed windows instead of VAD
    python m2.py --show-transcript        # also echo the transcript (stderr)

Nothing recorded or written to disk. Ctrl-C to stop.
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from app import assist, audio, pipeline, transcribe
from app.kb import chunk as kbchunk, index as kbindex, ingest
from app.retrieve import MemoEngine
from app.transcript import Transcript


def main() -> int:
    ap = argparse.ArgumentParser(description="Noisy Memo M2 - live transcript + retrieval")
    ap.add_argument("--kb", default="kb_files", help="KB folder (default: kb_files)")
    ap.add_argument("--target", help="capture source (default: active sink monitor)")
    ap.add_argument("--mic", action="store_true", help="capture the default mic (in-person)")
    ap.add_argument("--list", action="store_true", help="list capture sources and exit")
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
                    help="also print raw retrieval snippets (hidden by default when assist is on)")
    ap.add_argument("--show-transcript", action="store_true", help="echo transcript lines to stderr")
    args = ap.parse_args()

    if args.list:
        for name in audio.list_sources():
            print(name)
        return 0

    folder = Path(args.kb)
    if not folder.is_dir():
        print(f"no such KB folder: {folder}", file=sys.stderr)
        return 1
    docs = ingest.load_folder(folder)
    chunks = kbchunk.chunk_docs(docs)
    print(f"[noisy-memo M2] KB: {len(docs)} files -> {len(chunks)} chunks; loading models ...",
          file=sys.stderr)
    if not chunks:
        print(f"[noisy-memo M2] empty KB. Add files to {folder}/ and rerun.", file=sys.stderr)
        return 1
    kb = kbindex.KBIndex()
    kb.build(chunks)
    model = transcribe.load_model(args.model, cpu_threads=args.threads)

    target = audio.DEFAULT_MIC if args.mic else (args.target or audio.default_monitor())
    mode = f"fixed {args.seconds:.0f}s windows" if args.no_vad else "VAD endpointing"
    print(f"[noisy-memo M2] capturing: {target}  ({mode})", file=sys.stderr)
    print("[noisy-memo M2] live memo running. Ctrl-C to stop.\n", file=sys.stderr)

    transcript = Transcript(keep_seconds=max(args.window, args.assist_window))
    memo = MemoEngine(kb, k=args.k, min_score=args.min_score)

    assist_worker = None
    if not args.no_assist:
        key = assist.get_key()
        if key:
            assist_worker = assist.AssistWorker(
                assist.Assistant(key), kb,
                on_result=lambda a: print(f"\n\U0001f4a1 {a}\n", flush=True),
                k=args.k, min_interval=args.assist_every)
            print("[noisy-memo M2] LLM assist: on (Kimi)", file=sys.stderr)
        else:
            print("[noisy-memo M2] no MOONSHOT_API_KEY — assist off (v1 mode)", file=sys.stderr)
    show_notes = args.show_notes or assist_worker is None

    stop = threading.Event()
    stream = pipeline.chunk_stream(
        target, stop, use_vad=not args.no_vad, seconds=args.seconds,
        max_segment_s=args.max_segment,
    )
    try:
        for chunk_audio in stream:
            texts = transcribe.transcribe(model, chunk_audio)
            for text in texts:
                transcript.add(text)
                if args.show_transcript:
                    print(f"  … {text}", file=sys.stderr, flush=True)
            if show_notes:
                for item in memo.update(transcript.text(args.window)):
                    snippet = " ".join(item.text.split())[:240]
                    print(f"[{item.score:.2f}] {item.label}: {snippet}", flush=True)
            if assist_worker and texts:
                assist_worker.submit(transcript.text(args.assist_window),
                                     retrieval=transcript.text(args.window),
                                     urgent=any(assist.is_question(t) for t in texts))
    except KeyboardInterrupt:
        print("\n[noisy-memo M2] stopping ...", file=sys.stderr)
    finally:
        stop.set()
        stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
