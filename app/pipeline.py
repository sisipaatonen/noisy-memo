"""Shared capture -> audio-chunk plumbing for the M2/M3 pipelines.

Spawns the capture thread and yields audio chunks ready for ASR, either by VAD
end-of-speech segmentation (default) or fixed-length windows (--no-vad).
"""
from __future__ import annotations

import queue
import threading

import numpy as np

from . import audio
from .vad import Segmenter


def chunk_stream(target: str, stop: threading.Event, *, use_vad: bool = True,
                 seconds: float = 12.0, max_segment_s: float = 15.0,
                 aggressiveness: int = 1):
    """Yield float32 mono 16 kHz audio chunks from `target` until `stop` is set."""
    frames: "queue.Queue[np.ndarray]" = queue.Queue()
    cap = threading.Thread(
        target=lambda: [frames.put(f) for f in audio.capture(target, stop)],
        daemon=True,
    )
    cap.start()
    try:
        if use_vad:
            seg = Segmenter(aggressiveness=aggressiveness, max_segment_s=max_segment_s)
            while not stop.is_set():
                try:
                    frame = frames.get(timeout=0.5)
                except queue.Empty:
                    continue
                for chunk in seg.push(frame):
                    yield chunk
        else:
            buf: list[np.ndarray] = []
            have = 0
            need = int(audio.SAMPLE_RATE * seconds)
            while not stop.is_set():
                try:
                    frame = frames.get(timeout=0.5)
                except queue.Empty:
                    continue
                buf.append(frame)
                have += len(frame)
                if have >= need:
                    yield np.concatenate(buf)
                    buf, have = [], 0
    finally:
        cap.join(timeout=2)
