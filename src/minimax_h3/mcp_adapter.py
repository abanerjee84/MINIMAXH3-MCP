from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import TextContent

from .client import Client
from .config import load_settings
from .schema import VideoRequest

settings = load_settings()


def _client():
    return Client(settings)


def structured(value: dict):
    return {"content": [TextContent(type="text", text=json.dumps(value))], "structuredContent": value}


def _submit(data: dict):
    try:
        req = VideoRequest.model_validate(data)
        return structured(_client().submit(req.model_dump()))
    except ValueError as exc:
        return structured({"error": str(exc)})


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _upload(path: str) -> dict:
    src = Path(path)
    if not src.is_file():
        return {"error": f"File not found: {path}"}
    if src.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".mp4"}:
        return {"error": "Only PNG/JPEG/WebP images and MP4 videos are supported"}
    dest_dir = settings.home / "inputs"
    dest_dir.mkdir(exist_ok=True)
    dest = dest_dir / f"{_file_digest(src)}{src.suffix.lower()}"
    if not dest.exists():
        shutil.copyfile(src, dest)
    return {"uri": f"file:///{dest.as_posix()}", "path": str(dest), "bytes": dest.stat().st_size}


def register(server: FastMCP):
    @server.tool(description="Generate a text-to-video-and-audio (T2VA) clip locally on the RTX 3060. short_edge 360/480/720/768 (dimensions snap up to multiples of 32); aspect_ratio 16:9, 9:16, 1:1, 4:3, 3:4. Default 480p 16:9, 5 seconds, 4 steps with the LightX2V Turbo LoRA.")
    def generate_video(prompt: str, duration_seconds: float = 5.0, short_edge: int = 480, aspect_ratio: str = "16:9",
                       num_inference_steps: int | None = None, speed_lora: bool = True,
                       seed: int = -1, client_request_id: str = ""):
        return _submit({"prompt": prompt, "task": "t2va", "short_edge": short_edge, "aspect_ratio": aspect_ratio,
                        "duration_seconds": duration_seconds, "num_inference_steps": num_inference_steps,
                        "speed_lora": speed_lora,
                        "seed": seed if seed != -1 else None, "client_request_id": client_request_id or None})

    @server.tool(description="Generate a first/last-frame video-and-audio (FL2VA) clip from one or two local image keyframes. frame_index 0 = first frame, -1 = last frame.")
    def fl2va_video(prompt: str, first_frame: str, last_frame: str = "", duration_seconds: float = 5.0,
                    short_edge: int = 480, aspect_ratio: str = "auto", num_inference_steps: int | None = None,
                    speed_lora: bool = True, seed: int = -1):
        conditions = []
        for path, index in [(first_frame, 0), (last_frame, -1)]:
            if path:
                uploaded = _upload(path)
                if "error" in uploaded:
                    return structured(uploaded)
                conditions.append({"type": "image", "uri": uploaded["uri"], "role": "keyframe", "frame_index": index})
        return _submit({"prompt": prompt, "task": "fl2va", "short_edge": short_edge, "aspect_ratio": aspect_ratio,
                        "duration_seconds": duration_seconds, "num_inference_steps": num_inference_steps,
                        "speed_lora": speed_lora,
                        "seed": seed if seed != -1 else None, "conditions": conditions})

    @server.tool(description="Generate a reference-conditioned video-and-audio (Ref2VA) clip from a local image or video reference.")
    def ref2va_video(prompt: str, reference: str, kind: str = "image", duration_seconds: float = 5.0,
                     short_edge: int = 480, aspect_ratio: str = "16:9", num_inference_steps: int | None = None,
                     speed_lora: bool = True, seed: int = -1):
        uploaded = _upload(reference)
        if "error" in uploaded:
            return structured(uploaded)
        cond_type = "image" if kind == "image" else "video"
        return _submit({"prompt": prompt, "task": "ref2va", "short_edge": short_edge, "aspect_ratio": aspect_ratio,
                        "duration_seconds": duration_seconds, "num_inference_steps": num_inference_steps,
                        "speed_lora": speed_lora,
                        "seed": seed if seed != -1 else None,
                        "conditions": [{"type": cond_type, "uri": uploaded["uri"], "role": "reference"}]})

    @server.tool(description="Upload a local image or MP4 reference for FL2VA/Ref2VA jobs and return its file:// URI.")
    def upload_media(path: str):
        return structured(_upload(path))

    @server.tool(description="Get queued/running/succeeded/failed/cancelled status, progress, error and output path for a video job.")
    def get_video_job(job_id: str):
        try:
            return structured(_client().job(job_id))
        except RuntimeError as exc:
            return structured({"error": str(exc)})

    @server.tool(description="Wait for a video job to finish and return its result.")
    def wait_video_job(job_id: str):
        try:
            return structured(_client().wait(job_id))
        except (RuntimeError, TimeoutError) as exc:
            return structured({"error": str(exc)})

    @server.tool(description="Cancel a queued or running video job.")
    def cancel_video_job(job_id: str):
        try:
            return structured(_client().cancel(job_id))
        except RuntimeError as exc:
            return structured({"error": str(exc)})

    @server.tool(description="Check the video service, RTX 3060 pinning, sd-server, weights, Turbo LoRA files and RAM headroom.")
    def video_service_status():
        try:
            return structured(_client().health())
        except RuntimeError as exc:
            return structured({"error": str(exc)})

    @server.tool(description="Stop the sd-server process and free GPU VRAM and pinned RAM (also happens automatically after every job unless keep_warm is enabled).")
    def unload_video_gpu():
        try:
            client = _client()
            if not client.reachable():
                return structured({"status": "not_running"})
            return structured(client.unload())
        except RuntimeError as exc:
            return structured({"error": str(exc)})


def run_mcp():
    server = FastMCP("minimax-h3-local", host="127.0.0.1", port=settings.port)
    register(server)
    server.run()
