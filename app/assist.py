"""v2 - live LLM assist over the transcript + retrieved notes (Kimi K2.6).

Given the rolling transcript and the top KB chunks, ask Kimi whether there is
something genuinely useful to surface right now (an answer to a question just
asked, a key fact from the notes, a short explanation of a concept being
discussed). The model self-gates with 'SKIP' so the user isn't flooded.

This is the one part of the app that leaves the device: the transcript (which
includes other people's speech) is sent to Moonshot. Run without it (--no-assist,
or no MOONSHOT_API_KEY) to stay fully local — that is plain v1 behaviour.
"""
from __future__ import annotations

import collections
import os
import subprocess
import sys
import threading
import time

import requests

MODEL = "kimi-k2.6"
URL = "https://api.moonshot.ai/v1/chat/completions"
KEY_NAME = "MOONSHOT_API_KEY"

SYSTEM = (
    "You are a silent real-time assistant helping the user during a live meeting "
    "or lecture. You are given a rolling transcript of what is being said and notes "
    "the user prepared beforehand. Decide if there is something genuinely useful to "
    "show the user RIGHT NOW:\n"
    "- a concise answer to a question just asked of the user;\n"
    "- a key fact from their notes relevant to this moment;\n"
    "- a short, plain-language explanation of a concept or term being discussed;\n"
    "- a brief correction of something clearly wrong.\n"
    "Be very selective. If nothing is clearly worth surfacing, reply with exactly "
    "SKIP. Otherwise reply with at most two short sentences — no preamble, no "
    "markdown, no quotes. Prefer the user's notes; do not invent facts."
)

_QUESTION_WORDS = {
    "what", "how", "where", "why", "who", "which", "when", "whose",
    "can", "could", "do", "does", "did", "is", "are", "was", "were",
    "should", "would", "will", "shall", "may", "might", "have", "has",
}


def is_question(text: str) -> bool:
    t = text.strip().lower()
    if not t:
        return False
    if t.endswith("?"):
        return True
    return t.split()[0].strip(",") in _QUESTION_WORDS


def get_key() -> str | None:
    """Env var first (cloud), then the local Paperclip `secrets` CLI."""
    val = os.environ.get(KEY_NAME)
    if val:
        return val
    try:
        out = subprocess.run(["secrets", "get", KEY_NAME],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return None


class Assistant:
    """Thin Kimi (non-thinking) client. Returns a short assist or None (SKIP)."""

    def __init__(self, key: str, max_tokens: int = 160, timeout: float = 20.0):
        self._key = key
        self._max_tokens = max_tokens
        self._timeout = timeout

    def help(self, transcript: str, notes: list[str]) -> str | None:
        notes_block = "\n".join(f"- {n}" for n in notes) if notes else "(no matching notes)"
        user = (f"PREPARED NOTES (most relevant right now):\n{notes_block}\n\n"
                f"RECENT TRANSCRIPT:\n{transcript}\n\n"
                "If something is genuinely useful, give it now; otherwise reply SKIP.")
        body = {
            "model": MODEL,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user}],
            "max_tokens": self._max_tokens,
            "temperature": 0.6,
            "thinking": {"type": "disabled"},
        }
        text = self._post(body)
        if not text:
            return None
        text = text.strip()
        if text.upper().strip(".:!- ").startswith("SKIP"):
            return None
        return text

    def _post(self, body: dict) -> str | None:
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        try:
            r = requests.post(URL, json=body, headers=headers, timeout=self._timeout)
            if r.status_code != 200 and "temperature" in r.text and "temperature" in body:
                body.pop("temperature", None)  # model re-locked the temp; let it default
                r = requests.post(URL, json=body, headers=headers, timeout=self._timeout)
            if r.status_code != 200:
                return None
            return r.json()["choices"][0]["message"]["content"]
        except Exception:
            return None


class AssistWorker:
    """Runs assist calls off the ASR thread: rate-limited, single-flight, with a
    fast path for direct questions and dedup of near-identical answers."""

    def __init__(self, assistant: Assistant, kb, on_result, k: int = 3,
                 min_interval: float = 12.0):
        self._assistant = assistant
        self._kb = kb
        self._on_result = on_result          # callable(str)
        self._k = k
        self._min_interval = min_interval
        self._last = 0.0
        self._busy = False
        self._lock = threading.Lock()
        self._recent: collections.deque = collections.deque(maxlen=6)

    def submit(self, context: str, retrieval: str | None = None,
               urgent: bool = False, now: float | None = None) -> None:
        """`context` = long transcript slice for the LLM; `retrieval` = short slice
        for the KB lookup (defaults to context)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._busy:
                return
            if not urgent and now - self._last < self._min_interval:
                return
            self._busy = True
            self._last = now
        retrieval = context if retrieval is None else retrieval
        threading.Thread(target=self._run, args=(context, retrieval), daemon=True).start()

    def _run(self, context: str, retrieval: str) -> None:
        try:
            notes = [c.text for c, _ in self._kb.query(retrieval, k=self._k)]
            answer = self._assistant.help(context, notes)
            if answer and not self._is_dup(answer):
                self._recent.append(answer)
                self._on_result(answer)
                print(f"[assist] ✓ {answer[:70]}", file=sys.stderr, flush=True)
            else:
                print("[assist] · skip (nothing useful right now)", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"[assist] error: {exc}", file=sys.stderr, flush=True)
        finally:
            with self._lock:
                self._busy = False

    def _is_dup(self, answer: str) -> bool:
        a = answer.lower().strip()
        return any(a == r or a[:50] == r[:50] for r in (x.lower().strip() for x in self._recent))
