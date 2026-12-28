from __future__ import annotations

import base64
import itertools
import json
import math
import mimetypes
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

from .config import (
    Settings,
    ffmpeg_binary,
    gpu_inventory,
    gpu_telemetry,
    ram_free_gib,
    sd_server_binary,
    select_gpu,
)
from .jobs import Cancelled
from .schema import VideoRequest

# LightX2V MiniMax-H3 Turbo: 4-step distilled LoRA, Euler, CFG 1.0, 768p-trained.
# Trained with video flow shift 6 (audio stays at 3); ComfyUI-format BF16 adapters.
TURBO_STEPS = 4
TURBO_FLOW_SHIFT = 6.0
BASE_STEPS = 20
BASE_FLOW_SHIFT = 12.0
TURBO_LORA_FILES = {
    "fl2va": "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
    "ref2va": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
}
ASPECT_RATIOS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4}
ALIGN = 32
TERMINAL_NATIVE = {"completed", "failed", "cancelled"}


def model_family(task: str) -> str:
    """t2va and fl2va share the FL2VA transformer; ref2va has its own weights."""
    return "ref2va" if task == "ref2va" else "fl2va"


def _align_up(value: float) -> int:
    return math.ceil(value / ALIGN) * ALIGN


def dimensions_for(short_edge: int, aspect_ratio: str, first_frame: Path | None = None) -> tuple[int, int]:
    """(width, height) for the short edge and aspect, snapped up to multiples of 32 (H3 requirement)."""
    if aspect_ratio == "auto":
        if first_frame and first_frame.is_file():
            try:
                from PIL import Image
                with Image.open(first_frame) as img:
                    size = (img.width, img.height)
            except (OSError, ValueError):
                size = None
            if size is not None:
                return _align_up(size[0]), _align_up(size[1])
        raise ValueError("aspect_ratio 'auto' needs an existing first-frame image")
    ratio = ASPECT_RATIOS.get(aspect_ratio)
    if ratio is None:
        raise ValueError(f"unknown aspect_ratio {aspect_ratio!r}")
    if ratio >= 1:
        return _align_up(short_edge * ratio), _align_up(short_edge)
    return _align_up(short_edge), _align_up(short_edge / ratio)


def frame_count_for(duration_seconds: float, fps: int = 24) -> int:
    """H3 frame counts are 5 + 17k; pick the nearest one to duration*fps."""
    target = duration_seconds * fps
    k = max(0, round((target - 5) / 17))
    return 5 + 17 * k


def local_path(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise ValueError(f"condition uri must be file://, got {uri!r}")
    path = unquote(parsed.path)
    if os.name == "nt" and len(path) >= 3 and path[0] == "/" and path[2] == ":":
        path = path[1:]  # file:///C:/x -> C:/x
    return Path(path)


def data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def log_error_lines(log_path: Path, limit: int = 3) -> list[str]:
    """Last `[E]` lines from an sd-server/sd-cli log, for concise job errors."""
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    errors = [line.strip() for line in text.splitlines() if line.strip().startswith("[E]")]
    return errors[-limit:]


def summarize_telemetry(samples: list[tuple[float, float]], elapsed_seconds: float) -> tuple[float | None, float | None]:
    """(avg_power_w, energy_wh) from (monotonic_seconds, watts) samples."""
    if not samples:
        return None, None
    avg_power = sum(w for _, w in samples) / len(samples)
    if len(samples) >= 2:
        energy_wh = sum((p0 + p1) / 2 * (t1 - t0) for (t0, p0), (t1, p1) in itertools.pairwise(samples)) / 3600.0
    else:
        energy_wh = avg_power * elapsed_seconds / 3600.0
    return round(avg_power, 1), round(energy_wh, 2)


def map_progress(prog: dict) -> tuple[str, int]:
    """Map an sd-server native job progress block to (stage, percent)."""
    stage = (prog.get("stage") or "").lower()
    completed, total = prog.get("completed"), prog.get("total")
    if stage == "sampling":
        if completed is not None and total:
            return "generating", 10 + int(70 * min(1.0, completed / total))
        return "generating", 20
    if stage in {"tiling", "vae_decode", "audio_decode", "upscaling", "adetailer"}:
        return "decoding", 85
    if stage == "encoding":
        return "encoding", 95
    if stage in {"queued", "waiting", "preparing", "loading", "conditioning"}:
        return "loading", 5
    return "generating", 50


def _is_sd_server_pid(pid: int) -> bool:
    if os.name == "nt":
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                 check=False, capture_output=True, text=True, timeout=10).stdout.lower()
            return "sd-server" in out
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        return "sd-server" in Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").lower()
    except OSError:
        return False


def _kill_pid(pid: int) -> bool:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False, capture_output=True, timeout=20)
        else:
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.5)
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def stop_orphan_server(home: Path) -> bool:
    """Kill an sd-server left behind by a crashed service (from the pid file)."""
    pidfile = home / "sd-server.pid"
    try:
        pid = int(json.loads(pidfile.read_text("utf-8"))["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        pidfile.unlink(missing_ok=True)
        return False
    killed = _is_sd_server_pid(pid) and _kill_pid(pid)
    pidfile.unlink(missing_ok=True)
    return killed


class SdCppBackend:
    """`sd-server` supervisor for MiniMax-H3 on the RTX 3060.

    Uses the native async video API for generation, progress and cancellation.
    Warm reuse requires the same model family and checkpoint.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._process: subprocess.Popen | None = None
        self._family: str | None = None
        self._diffusion: Path | None = None
        self._native_job_id: str | None = None
        self._lock = threading.RLock()

    # ---- paths ---------------------------------------------------------
    def models_dir(self) -> Path:
        return self.settings.home / (self.settings.models_dir or "models")

    def _checkpoint(self, path: str) -> Path:
        return self.models_dir() / path

    def _model_paths(self, family: str) -> dict[str, Path]:
        return {
            "diffusion": self._checkpoint(self.settings.diffusion_models.get(
                family, f"diffusion_models/minimax_h3_{family}-Q4_K_M.gguf",
            )),
            "vae": self._checkpoint(
                self.settings.video_vae_model or "vae/minimax_h3_video_vae_fp16.safetensors",
            ),
            "audio_vae": self._checkpoint("vae/minimax_h3_audio_vae_fp32.safetensors"),
            "llm": self._checkpoint(
                self.settings.text_encoder_model or "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
            ),
        }

    def lora_dir(self) -> Path:
        return self.models_dir() / "loras"

    def log_path(self) -> Path:
        return self.settings.home / "sd-server.log"

    def pid_path(self) -> Path:
        return self.settings.home / "sd-server.pid"

    def speed_lora_path(self, task: str) -> Path | None:
        path = self.lora_dir() / TURBO_LORA_FILES[model_family(task)]
        return path if path.is_file() else None

    # ---- requests ------------------------------------------------------
    def resolve_plan(self, req: VideoRequest) -> dict:
        """Select the checkpoint and Turbo schedule for the request."""
        family = model_family(req.task)
        merged = self.settings.turbo_diffusion_models.get(family) if req.speed_lora else None
        lora = self.speed_lora_path(req.task) if req.speed_lora and not merged else None
        turbo = bool(merged or lora)
        return {
            "diffusion": self._checkpoint(merged) if merged else self._model_paths(family)["diffusion"],
            "lora": lora,
            "turbo": turbo,
            "steps": req.num_inference_steps if req.num_inference_steps is not None else (TURBO_STEPS if turbo else BASE_STEPS),
            "flow_shift": (req.flow_shift if req.flow_shift is not None
                           else (TURBO_FLOW_SHIFT if turbo else BASE_FLOW_SHIFT)),
        }

    def _job_body(self, req: VideoRequest, plan: dict, width: int, height: int) -> dict:
        body: dict = {
            "prompt": req.prompt,
            "width": width,
            "height": height,
            "video_frames": frame_count_for(req.duration_seconds),
            "fps": 24,
            "seed": req.seed if req.seed is not None else 1101,
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": plan["steps"],
                "flow_shift": plan["flow_shift"],
                "guidance": {"txt_cfg": 1.0},
            },
            "lora": ([{"path": plan["lora"].name, "multiplier": 1.0}] if plan["lora"] is not None else []),
            "output_format": "mp4",
            "output_compression": 90,
            "preview": "none",
        }
        if req.task == "fl2va":
            for cond in req.conditions:
                path = local_path(cond.uri)
                if cond.frame_index == 0:
                    body["init_image"] = data_url(path)
                elif cond.frame_index == -1:
                    body["end_image"] = data_url(path)
        elif req.task == "ref2va":
            images, videos = [], []
            for cond in req.conditions:
                path = local_path(cond.uri)
                if cond.type == "image":
                    images.append(data_url(path))
                elif cond.type in {"video", "video_audio"}:
                    videos.append(data_url(path))
            body["ref_images"] = images
            if videos:
                body["ref_videos"] = videos
        return body

    def _server_argv(self, family: str, diffusion: Path | None = None) -> list[str]:
        paths = self._model_paths(family)
        argv = [
            sd_server_binary(self.settings.sd_server_path) or "sd-server",
            "--listen-ip", "127.0.0.1",
            "--listen-port", str(self.settings.server_port),
            "--diffusion-model", str(diffusion or paths["diffusion"]),
            "--vae", str(paths["vae"]),
            "--audio-vae", str(paths["audio_vae"]),
            "--llm", str(paths["llm"]),
            "--lora-model-dir", str(self.lora_dir()),
            "--model-dir", str(self.models_dir()),
            "--output-dir", str(self.settings.home / "outputs"),
            "--rng", "cpu",
            "--cfg-scale", "1.0",
            "--sampling-method", "euler",
            "--flow-shift", f"{TURBO_FLOW_SHIFT:g}",
            "--steps", str(TURBO_STEPS),
            "--fps", "24",
            "--weight-residency-ttl", "-1",
        ]
        if self.settings.memory_profile == "resident":
            strict = self.settings.strict_residency
            argv += [
                "--backend", "cuda0,te=cpu" if strict else "cuda0",
                "--params-backend", "disk,te=cpu,diffusion=cuda0" if strict else "disk,diffusion=cuda0",
                "--max-vram", "11",
                "--max-ram", "19" if strict else "14",
                "--mmap",
                "--log-level", "verbose",
            ]
            if strict:
                argv += ["--segmented-compute", "off", "--threads", "4"]
        else:
            argv.append("--offload-to-cpu")
        if self.settings.diffusion_attention != "auto":
            argv += ["--attn-type", f"diffusion={self.settings.diffusion_attention}"]
        if self.settings.attention_chunk_gib is not None:
            argv += ["--model-args", f"minimax_h3_attn_chunk_budget={self.settings.attention_chunk_gib:g}"]
        if self.settings.vae_temporal_overlap is not None:
            argv += ["--temporal-tiling", "--extra-tiling-args",
                     f"temporal_tile_overlap={self.settings.vae_temporal_overlap}"]
        if self.settings.token:
            argv += ["--api-key", self.settings.token]
        return argv

    # ---- server lifecycle ---------------------------------------------
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.settings.token}"} if self.settings.token else {}

    def _http(self, timeout: float = 30.0) -> httpx.Client:
        return httpx.Client(base_url=self.settings.server_url, headers=self._headers(),
                            timeout=timeout, trust_env=False)

    def server_healthy(self) -> bool:
        try:
            with self._http(timeout=3.0) as http:
                return http.get("/sdcpp/v1/capabilities").status_code == 200
        except httpx.HTTPError:
            return False

    def server_status(self) -> dict:
        running = self._process is not None and self._process.poll() is None
        return {
            "running": running,
            "family": self._family if running else None,
            "url": self.settings.server_url,
            "pid": self._process.pid if running else None,
        }

    def _write_pid(self):
        if self._process is not None:
            self.pid_path().write_text(json.dumps({"pid": self._process.pid, "family": self._family}), encoding="utf-8")

    def _clear_pid(self):
        self.pid_path().unlink(missing_ok=True)

    def _stop_locked(self):
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        self._process = None
        self._family = None
        self._diffusion = None
        self._clear_pid()

    def unload(self) -> dict:
        """Stop the warm sd-server: frees pinned RAM and GPU memory."""
        with self._lock:
            self._stop_locked()
        stop_orphan_server(self.settings.home)
        return {"status": "unloaded", "server": self.server_status()}

    def stop_current(self):
        """Cancel the in-flight native job (if any) and stop the server."""
        with self._lock:
            native_id = self._native_job_id
        if native_id:
            try:
                with self._http(timeout=10.0) as http:
                    http.post(f"/sdcpp/v1/jobs/{native_id}/cancel")
            except httpx.HTTPError:
                pass
        self.unload()

    def _start_locked(self, family: str, diffusion: Path) -> None:
        device = select_gpu(self.settings)
        paths = self._model_paths(family)
        paths["diffusion"] = diffusion
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise RuntimeError(f"Missing model files: {', '.join(missing)}")
        if (self.settings.memory_profile == "resident"
                and diffusion.stat().st_size >= int(device["total_mib"]) * 1024**2):
            raise RuntimeError(f"Diffusion checkpoint exceeds RTX 3060 VRAM: {diffusion}")
        self._stop_locked()
        stop_orphan_server(self.settings.home)
        if not sd_server_binary(self.settings.sd_server_path):
            raise RuntimeError("sd-server binary not found; run minimax-h3 doctor")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.settings.gpu_uuid
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if self.settings.memory_profile == "resident":
            env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
        if self.settings.reuse_cuda_buffers is not None:
            env["GGML_CUDA_REUSE_BUFFERS"] = "1" if self.settings.reuse_cuda_buffers else "0"
        ffmpeg = ffmpeg_binary()
        if ffmpeg:
            env["SD_FFMPEG_PATH"] = ffmpeg
            env["PATH"] = str(Path(ffmpeg).parent) + os.pathsep + env.get("PATH", "")
        log_path = self.log_path()
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        with log_path.open("ab") as log:
            self._process = subprocess.Popen(
                self._server_argv(family, diffusion), env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=log, cwd=self.settings.home, creationflags=flags,
                start_new_session=os.name != "nt",
            )
        self._family = family
        self._diffusion = diffusion
        self._write_pid()
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                errors = "; ".join(log_error_lines(log_path))
                self._process = None
                self._family = None
                self._diffusion = None
                self._clear_pid()
                raise RuntimeError(f"sd-server exited during startup: {errors or 'see ' + str(log_path)}")
            if self.server_healthy():
                return
            time.sleep(0.25)
        self._stop_locked()
        raise RuntimeError(f"sd-server did not become ready; see {log_path}")

    def ensure_server(self, family: str, diffusion: Path) -> None:
        """Start sd-server unless it is already warm for this checkpoint."""
        with self._lock:
            running = self._process is not None and self._process.poll() is None
            if running and (self._family, self._diffusion) == (family, diffusion) and self.server_healthy():
                return
            self._start_locked(family, diffusion)

    # ---- health --------------------------------------------------------
    def readiness(self) -> dict:
        binary = sd_server_binary(self.settings.sd_server_path)
        gpu = next((g for g in gpu_inventory()
                    if g["uuid"] == self.settings.gpu_uuid and "RTX 3060" in g["name"]), None)
        weights = self._model_paths("fl2va")
        configured = {
            self._checkpoint(model)
            for models in (self.settings.diffusion_models, self.settings.turbo_diffusion_models)
            for model in models.values()
        }
        missing = [str(p) for p in weights.values() if not p.is_file()]
        missing.extend(str(p) for p in sorted(configured - set(weights.values())) if not p.is_file())
        ram = ram_free_gib()
        ffmpeg = ffmpeg_binary()
        loras = {
            family: str(path) if (path := self.lora_dir() / name).is_file() else None
            for family, name in TURBO_LORA_FILES.items()
        }
        return {
            "sd_server": binary or "missing",
            "ffmpeg": ffmpeg or "missing",
            "gpu": gpu["name"] if gpu else "unavailable",
            "gpu_uuid": self.settings.gpu_uuid,
            "gpu_free_mib": int(gpu["free_mib"]) if gpu else 0,
            "ram_free_gib": ram,
            "missing_weights": missing,
            "speed_lora": loras,
            "memory_profile": self.settings.memory_profile,
            "strict_residency": self.settings.strict_residency,
            "turbo_diffusion_models": {
                family: str(self._checkpoint(path))
                for family, path in self.settings.turbo_diffusion_models.items()
            },
            "server": self.server_status(),
            "ready": bool(binary and ffmpeg and gpu and not missing and (ram is None or ram >= 16.0)),
        }

    # ---- generation ----------------------------------------------------
    def generate(self, req: VideoRequest, job_id: str, progress, cancel):
        try:
            return self._generate(req, job_id, progress, cancel)
        finally:
            if not self.settings.keep_warm:
                # Default: free GPU VRAM and the ~41 GiB of pinned RAM after
                # every run (other LLM workloads use this machine's RAM/GPU).
                self.unload()

    def _generate(self, req: VideoRequest, job_id: str, progress, cancel):
        plan = self.resolve_plan(req)
        family = model_family(req.task)
        out_dir = self.settings.home / "outputs"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"{job_id}.mp4"
        first = next((local_path(c.uri) for c in req.conditions if c.frame_index == 0), None)
        width, height = dimensions_for(req.short_edge, req.aspect_ratio, first)
        progress("loading", 5)
        self.ensure_server(family, plan["diffusion"])
        body = self._job_body(req, plan, width, height)
        started = time.monotonic()
        samples: list[tuple[float, float]] = []
        max_temp: float | None = None
        peak_vram: float | None = None
        last_sample = 0.0
        log_path = self.log_path()
        with self._http(timeout=60.0) as http:
            response = http.post("/sdcpp/v1/vid_gen", json=body)
            if response.status_code != 202:
                raise RuntimeError(f"sd-server rejected job (HTTP {response.status_code}): {response.text[:500]}")
            native_id = response.json()["id"]
            with self._lock:
                self._native_job_id = native_id
            deadline = started + 3600.0
            try:
                status = "failed"
                job: dict = {}
                while True:
                    if cancel.is_set():
                        raise Cancelled()
                    response = http.get(f"/sdcpp/v1/jobs/{native_id}")
                    if response.status_code != 200:
                        raise RuntimeError(f"sd-server job lookup failed (HTTP {response.status_code}): {response.text[:300]}")
                    job = response.json()
                    status = job.get("status", "")
                    now = time.monotonic()
                    if now - last_sample >= 5.0:
                        last_sample = now
                        sample = gpu_telemetry(self.settings.gpu_uuid)
                        if sample:
                            if sample["temp_c"] is not None:
                                max_temp = max(max_temp or 0.0, sample["temp_c"])
                            if sample["power_w"] is not None:
                                samples.append((now, sample["power_w"]))
                            if sample["vram_mib"] is not None:
                                peak_vram = max(peak_vram or 0.0, sample["vram_mib"])
                    if status in TERMINAL_NATIVE:
                        break
                    if now >= deadline:
                        try:
                            http.post(f"/sdcpp/v1/jobs/{native_id}/cancel")
                        except httpx.HTTPError:
                            pass
                        raise TimeoutError("sd-server generation timed out")
                    stage, pct = map_progress(job.get("progress") or {})
                    progress(stage, pct)
                    time.sleep(1.0)
            except Cancelled:
                # Stop the native job and give the server a moment to reach a
                # terminal state so the next queued clip does not wait behind it.
                try:
                    http.post(f"/sdcpp/v1/jobs/{native_id}/cancel")
                except httpx.HTTPError:
                    pass
                settle = time.monotonic() + 90.0
                while time.monotonic() < settle:
                    try:
                        check = http.get(f"/sdcpp/v1/jobs/{native_id}")
                        if check.status_code != 200 or check.json().get("status") in TERMINAL_NATIVE:
                            break
                    except httpx.HTTPError:
                        break
                    time.sleep(0.5)
                raise
            except httpx.HTTPError as exc:
                raise RuntimeError(f"sd-server connection error: {exc}") from exc
            finally:
                with self._lock:
                    self._native_job_id = None
        if status == "cancelled":
            raise Cancelled()
        if status == "failed":
            message = (job.get("error") or {}).get("message") or "; ".join(log_error_lines(log_path)) or "unknown error"
            raise RuntimeError(f"sd-server generation failed: {message}")
        result = job.get("result") or {}
        payload = result.get("b64_json")
        if not payload:
            raise RuntimeError("sd-server returned no video payload")
        tmp = out_path.with_suffix(".mp4.tmp")
        tmp.write_bytes(base64.b64decode(payload))
        tmp.replace(out_path)
        elapsed = time.monotonic() - started
        avg_power, energy_wh = summarize_telemetry(samples, elapsed)
        progress("done", 100)
        return {
            "video_path": str(out_path),
            "width": width, "height": height,
            "short_edge": req.short_edge, "aspect_ratio": req.aspect_ratio,
            "duration_seconds": req.duration_seconds,
            "num_frames": int(result.get("frame_count") or frame_count_for(req.duration_seconds)),
            "fps": int(result.get("fps") or 24),
            "num_inference_steps": plan["steps"],
            "flow_shift": plan["flow_shift"],
            "speed_lora": TURBO_LORA_FILES[family] if plan["turbo"] else None,
            "seed": req.seed if req.seed is not None else 1101,
            "task": req.task,
            "bytes": out_path.stat().st_size,
            "elapsed_seconds": round(elapsed, 1),
            "avg_gpu_power_w": avg_power,
            "gpu_energy_wh": energy_wh,
            "max_gpu_temp_c": max_temp,
            "peak_gpu_vram_mib": peak_vram,
            "backend": "sd-server",
        }
