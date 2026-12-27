from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from .backend import SdCppBackend
from .config import Settings, gpu_telemetry, load_settings
from .jobs import JobStore
from .schema import VideoRequest

log = logging.getLogger("minimax_h3.service")
app = FastAPI(title="MiniMax-H3 local video service")

settings: Settings | None = None
store: JobStore | None = None
backend: SdCppBackend | None = None


def _stop(tasks: BackgroundTasks):
    def _shutdown():
        if backend:
            backend.stop_current()
        time.sleep(0.2)
        os._exit(0)
    tasks.add_task(_shutdown)


def _unload():
    if backend:
        backend.unload()
    return {"status": "unloaded", "server": backend.server_status() if backend else None,
            "gpu": gpu_telemetry(settings.gpu_uuid) if settings else None}


def _auth(request: Request):
    if request.headers.get("authorization") != "Bearer " + settings.token:
        raise HTTPException(401, "Invalid token")


@app.on_event("startup")
def _startup():
    global settings, store, backend
    settings = load_settings()
    backend = SdCppBackend(settings)
    store = JobStore(settings.home, backend)
    store.start()


@app.on_event("shutdown")
def _shutdown():
    if store:
        store.close()
    if backend:
        backend.stop_current()


@app.get("/health")
def health():
    ready = backend.readiness() if backend else {}
    return {"service": "minimax-h3-local", "home": str(settings.home),
            "port": settings.port, "inference": ready}


@app.post("/admin/shutdown")
def shutdown(request: Request, tasks: BackgroundTasks):
    _auth(request)
    _stop(tasks)
    return {"status": "stopping"}


@app.post("/admin/unload")
def unload(request: Request):
    """Stop the sd-server process, freeing GPU VRAM and pinned system RAM."""
    _auth(request)
    return _unload()


@app.post("/v1/jobs")
async def submit(request: Request):
    _auth(request)
    try:
        req = VideoRequest.model_validate(await request.json())
        return store.submit(req)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OverflowError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, request: Request):
    _auth(request)
    try:
        return store.get(job_id)
    except KeyError as exc:
        raise HTTPException(404, f"Unknown job {job_id}") from exc


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request):
    _auth(request)
    try:
        return store.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(404, f"Unknown job {job_id}") from exc


@app.get("/v1/jobs/{job_id}/video")
def job_video(job_id: str, request: Request):
    _auth(request)
    try:
        result = store.get(job_id)
    except KeyError as exc:
        raise HTTPException(404, f"Unknown job {job_id}") from exc
    if result["status"] != "succeeded" or not result.get("result", {}).get("video_path"):
        raise HTTPException(409, "Video is not ready")
    path = Path(result["result"]["video_path"])
    if not path.is_file():
        raise HTTPException(410, "Video file was removed")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/v1/ready")
def ready(request: Request):
    _auth(request)
    return backend.readiness()


def run_server():
    import uvicorn
    settings = load_settings()
    uvicorn.run(app, host="127.0.0.1", port=settings.port, log_level="warning")
