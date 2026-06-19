"""Audio capture -> float32 16 kHz mono frames.

Reads from a named source via parec (PulseAudio-compat). parec attaches
reliably to a source *by name* — including `.monitor` sources and the
@DEFAULT_MONITOR@ / @DEFAULT_SOURCE@ aliases. (pw-record --target was the wrong
tool: when the name didn't resolve it silently fell back to the default source,
i.e. the microphone.) No drivers, fully reversible: we only *read* a source.

  - Online meetings: capture the output sink's monitor (the remote voices).
  - In-person meetings: capture the mic source (the room).
"""
from __future__ import annotations

import select
import subprocess
import threading

import numpy as np

SAMPLE_RATE = 16_000              # what Whisper wants; PipeWire resamples for us
CHANNELS = 1
DEFAULT_MONITOR = "@DEFAULT_MONITOR@"   # default sink's monitor (online mode)
DEFAULT_MIC = "@DEFAULT_SOURCE@"        # default capture device (in-person mode)
_BYTES_PER_SAMPLE = 4             # float32le


def default_monitor() -> str:
    """Resolved monitor source name for the active output sink (for display)."""
    sink = subprocess.run(
        ["pactl", "get-default-sink"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return f"{sink}.monitor"


def list_sources() -> list[str]:
    """All capture source names (for letting the user pick a target)."""
    out = subprocess.run(
        ["pactl", "list", "sources", "short"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()
    return [line.split("\t")[1] for line in out if "\t" in line]


def capture(target: str, stop: threading.Event, read_bytes: int = 8192):
    """Yield float32 mono frames (~[-1, 1]) from `target` at 16 kHz.

    Spawns parec streaming raw f32 to stdout and reads it in small blocks.
    `select` lets us poll `stop` every 0.25 s so shutdown is prompt; the finally
    block always terminates parec (nothing lingers, nothing on disk).
    """
    proc = subprocess.Popen(
        [
            "parec",
            "--device", target,
            "--rate", str(SAMPLE_RATE),
            "--channels", str(CHANNELS),
            "--format", "float32le",
        ],
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    leftover = b""
    try:
        while not stop.is_set():
            ready, _, _ = select.select([proc.stdout], [], [], 0.25)
            if not ready:
                continue
            chunk = proc.stdout.read(read_bytes)
            if not chunk:
                break  # EOF: parec exited
            buf = leftover + chunk
            n = len(buf) - (len(buf) % _BYTES_PER_SAMPLE)
            leftover = buf[n:]
            if n:
                yield np.frombuffer(buf[:n], dtype=np.float32)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
