"""faster-whisper transcription: English-only, CPU, tuned for streaming.

English-only weights (small.en), int8 on CPU. Settings favour low latency and
fewer hallucinations over the small accuracy gain of the defaults.
"""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

MODEL_SIZE = "small.en"


def load_model(model_size: str = MODEL_SIZE, cpu_threads: int = 0) -> WhisperModel:
    # First run downloads the weights to the HF cache, then runs offline.
    # cpu_threads=0 lets CTranslate2 choose; pass a value to pin to cores.
    return WhisperModel(model_size, device="cpu", compute_type="int8",
                        cpu_threads=cpu_threads)


def transcribe(model: WhisperModel, audio: np.ndarray) -> list[str]:
    """Return non-empty text segments for one audio chunk (float32 mono 16k)."""
    segments, _ = model.transcribe(
        audio,
        language="en",
        beam_size=1,                        # lower latency than the default 5
        condition_on_previous_text=False,   # less drift when streaming chunks
        vad_filter=True,                    # skip silence -> fewer hallucinations
    )
    return [seg.text.strip() for seg in segments if seg.text.strip()]
