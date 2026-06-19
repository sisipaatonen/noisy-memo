"""M3 - FastAPI app: live memo over WebSocket.

The capture -> ASR -> transcript -> retrieval pipeline runs in a background
thread (it's blocking/CPU-heavy); memo items are handed to the asyncio event
loop and broadcast to connected browsers. Nothing is recorded or written to
disk; the memo lives only in memory and is dropped on exit.
"""
from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import assist, audio, pipeline, transcribe
from .kb import chunk as kbchunk, index as kbindex, ingest
from .retrieve import MemoEngine
from .transcript import Transcript

WEB_DIR = Path(__file__).parent / "web"
HISTORY_CAP = 100
HEARD_SECONDS = 15.0   # rolling transcript shown in the "heard:" line


@dataclass
class Config:
    kb: str = "kb_files"
    target: str | None = None
    mic: bool = False
    vad: bool = True
    seconds: float = 12.0
    max_segment: float = 15.0
    model: str = "small.en"
    threads: int = 0
    window: float = 25.0
    k: int = 3
    min_score: float = 0.55
    assist: bool = True
    assist_every: float = 12.0
    assist_window: float = 60.0
    show_notes: bool = False


class Hub:
    """Fan-out from the worker thread to all connected WebSocket clients."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.history: list[dict] = []
        self.last_status: dict | None = None
        self.loop: asyncio.AbstractEventLoop | None = None

    def publish(self, item: dict) -> None:
        # Called from the worker thread; hop onto the event loop thread.
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._fanout, item)

    def _fanout(self, item: dict) -> None:
        kind = item.get("type")
        if kind == "memo":
            self.history.append(item)
            del self.history[:-HISTORY_CAP]
        elif kind == "status":
            self.last_status = item
        for ws in list(self.clients):
            asyncio.create_task(self._send(ws, item))

    async def _send(self, ws: WebSocket, item: dict) -> None:
        try:
            await ws.send_json(item)
        except Exception:
            self.clients.discard(ws)


def run_pipeline(cfg: Config, hub: Hub, stop: threading.Event) -> None:
    """Blocking pipeline; publishes 'status', 'transcript', and 'memo' events."""
    hub.publish({"type": "status", "text": "loading models and knowledge base…"})
    folder = Path(cfg.kb)
    if not folder.is_dir():
        hub.publish({"type": "status", "text": f"error: no KB folder {folder}"})
        return
    chunks = kbchunk.chunk_docs(ingest.load_folder(folder))
    if not chunks:
        hub.publish({"type": "status", "text": f"error: empty KB ({folder})"})
        return
    kb = kbindex.KBIndex()
    kb.build(chunks)
    model = transcribe.load_model(cfg.model, cpu_threads=cfg.threads)

    target = audio.DEFAULT_MIC if cfg.mic else (cfg.target or audio.default_monitor())
    transcript = Transcript(keep_seconds=max(cfg.window, cfg.assist_window))
    memo = MemoEngine(kb, k=cfg.k, min_score=cfg.min_score)

    assist_worker = None
    if cfg.assist:
        key = assist.get_key()
        if key:
            assist_worker = assist.AssistWorker(
                assist.Assistant(key), kb,
                on_result=lambda a: hub.publish({"type": "assist", "text": a}),
                k=cfg.k, min_interval=cfg.assist_every)

    # When the LLM assist is on, the synthesized answer is the output; the raw
    # retrieval cards are hidden unless explicitly requested.
    show_notes = cfg.show_notes or assist_worker is None

    hub.publish({"type": "status", "text": f"listening · {target}"})
    for chunk_audio in pipeline.chunk_stream(
        target, stop, use_vad=cfg.vad, seconds=cfg.seconds, max_segment_s=cfg.max_segment,
    ):
        texts = transcribe.transcribe(model, chunk_audio)
        for text in texts:
            transcript.add(text)
        if texts:
            hub.publish({"type": "transcript", "text": transcript.text(HEARD_SECONDS)})
        if show_notes:
            for item in memo.update(transcript.text(cfg.window)):
                hub.publish({
                    "type": "memo",
                    "text": " ".join(item.text.split()),
                    "source": item.label,
                    "file": item.source,
                    "score": round(item.score, 2),
                })
        if assist_worker and texts:
            assist_worker.submit(transcript.text(cfg.assist_window),
                                 retrieval=transcript.text(cfg.window),
                                 urgent=any(assist.is_question(t) for t in texts))


def create_app(cfg: Config) -> FastAPI:
    hub = Hub()
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.loop = asyncio.get_running_loop()
        worker = threading.Thread(target=run_pipeline, args=(cfg, hub, stop), daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join(timeout=3)

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        hub.clients.add(websocket)
        if hub.last_status is not None:
            await websocket.send_json(hub.last_status)
        for item in list(hub.history):
            await websocket.send_json(item)
        try:
            while True:
                msg = await websocket.receive_text()
                if msg == "clear":
                    hub.history.clear()
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.discard(websocket)

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
