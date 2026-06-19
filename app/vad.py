"""Voice-activity segmentation: a stream of audio frames -> speech segments.

Emits a segment on detected end-of-speech (a short trailing pause), or when a
segment runs past a max length (so continuous monologue still chunks). This
replaces fixed-window chunking: short utterances surface quickly and chunks no
longer cut mid-sentence, which makes retrieval queries cleaner and more precise.

Uses webrtcvad on 20 ms / 16 kHz / 16-bit frames (the classic triggered
collector: trigger when a padding window is mostly voiced, end after a run of
trailing silence).
"""
from __future__ import annotations

import collections

import numpy as np
import webrtcvad

from . import audio

_FRAME_MS = 20
_FRAME_LEN = audio.SAMPLE_RATE * _FRAME_MS // 1000   # 320 samples at 16 kHz


class Segmenter:
    def __init__(self, aggressiveness: int = 1, padding_ms: int = 300,
                 trigger_ratio: float = 0.9, hangover_ms: int = 900,
                 max_segment_s: float = 15.0):
        self._vad = webrtcvad.Vad(aggressiveness)
        self._ring: collections.deque = collections.deque(maxlen=padding_ms // _FRAME_MS)
        self._ratio = trigger_ratio
        self._hangover = hangover_ms // _FRAME_MS
        self._max_frames = int(max_segment_s * 1000 // _FRAME_MS)
        self._triggered = False
        self._voiced: list[np.ndarray] = []
        self._silence_run = 0
        self._tail = np.zeros(0, dtype=np.float32)

    def _is_speech(self, frame: np.ndarray) -> bool:
        pcm = (np.clip(frame, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        return self._vad.is_speech(pcm, audio.SAMPLE_RATE)

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        """Feed float32 samples; return any speech segments completed by them."""
        self._tail = np.concatenate([self._tail, samples]) if self._tail.size else samples
        out: list[np.ndarray] = []
        nframes = self._tail.size // _FRAME_LEN
        for i in range(nframes):
            seg = self._step(self._tail[i * _FRAME_LEN:(i + 1) * _FRAME_LEN])
            if seg is not None:
                out.append(seg)
        self._tail = self._tail[nframes * _FRAME_LEN:].copy()
        return out

    def _step(self, frame: np.ndarray):
        speech = self._is_speech(frame)
        if not self._triggered:
            self._ring.append((frame, speech))
            voiced = sum(1 for _, s in self._ring if s)
            if self._ring.maxlen and voiced > self._ratio * self._ring.maxlen:
                self._triggered = True
                self._voiced = [f for f, _ in self._ring]
                self._ring.clear()
                self._silence_run = 0
            return None
        # in a speech segment
        self._voiced.append(frame)
        self._silence_run = 0 if speech else self._silence_run + 1
        if self._silence_run >= self._hangover or len(self._voiced) >= self._max_frames:
            return self._emit()
        return None

    def _emit(self) -> np.ndarray:
        seg = np.concatenate(self._voiced)
        self._triggered = False
        self._voiced = []
        self._ring.clear()
        self._silence_run = 0
        return seg

    def flush(self):
        """Return any in-progress segment (call on shutdown)."""
        return self._emit() if self._triggered and self._voiced else None
