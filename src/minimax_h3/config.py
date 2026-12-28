from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    home: Path
    port: int = 8766
    server_port: int = 8767
    gpu_uuid: str = ""
    token: str = ""
    # Stop sd-server after each job unless warm reuse is enabled.
    keep_warm: bool = False
    sd_server_path: str | None = None
    memory_profile: str = "streamed"
    strict_residency: bool = False
    models_dir: str | None = None
    diffusion_models: dict[str, str] = field(default_factory=dict)
    turbo_diffusion_models: dict[str, str] = field(default_factory=dict)
    text_encoder_model: str | None = None
    video_vae_model: str | None = None
    vae_temporal_overlap: int | None = None
    diffusion_attention: str = "auto"
    attention_chunk_gib: float | None = None
    reuse_cuda_buffers: bool | None = None

    def __post_init__(self):
        if self.memory_profile not in {"streamed", "resident"}:
            raise ValueError("memory_profile must be streamed or resident")
        if self.strict_residency and self.memory_profile != "resident":
            raise ValueError("strict_residency requires the resident memory profile")
        if self.diffusion_attention not in {"auto", "flash", "sage", "sol"}:
            raise ValueError("diffusion_attention must be auto, flash, sage or sol")
        if self.vae_temporal_overlap is not None and (
            type(self.vae_temporal_overlap) is not int or self.vae_temporal_overlap < 0
        ):
            raise ValueError("vae_temporal_overlap must be a nonnegative integer")
        if self.attention_chunk_gib is not None and (
            not math.isfinite(self.attention_chunk_gib) or self.attention_chunk_gib < 0
        ):
            raise ValueError("attention_chunk_gib must be a finite, nonnegative number")
        for mapping in (self.diffusion_models, self.turbo_diffusion_models):
            if not isinstance(mapping, dict) or any(
                family not in {"fl2va", "ref2va"} or not isinstance(path, str) or not path.strip()
                for family, path in mapping.items()
            ):
                raise ValueError("Model overrides must map fl2va or ref2va to a checkpoint path")

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def server_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


    def save(self):
        self.home.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data.pop("home")
        temp = self.home / "config.json.tmp"
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp.replace(self.home / "config.json")


def gpu_inventory() -> list[dict]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return [dict(zip(("uuid", "name", "total_mib", "free_mib"), (x.strip() for x in line.split(",")), strict=True))
                for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def ffmpeg_binary() -> str | None:
    """FFmpeg used by sd-cli to mux MP4 output (SD_FFMPEG_PATH or PATH)."""
    env = os.environ.get("SD_FFMPEG_PATH")
    if env and Path(env).is_file():
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    if os.name == "nt":
        for candidate in (
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
            ROOT / "vendor" / "sd-cpp" / "ffmpeg.exe",
            ROOT / "vendor" / "ffmpeg" / "ffmpeg.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    return None


def gpu_telemetry(gpu_uuid: str = "") -> dict | None:
    """One nvidia-smi sample for the pinned GPU: temp (C), power (W), utilization (%), VRAM (MiB)."""
    if not gpu_uuid:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        parts = [x.strip() for x in result.stdout.strip().splitlines()[0].split(",")]
        temp, power, util, mem = (float(x) if x not in {"[N/A]", "[Not Supported]", ""} else None for x in parts)
        return {"temp_c": temp, "power_w": power, "util_pct": util, "vram_mib": mem}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def ram_free_gib() -> float | None:
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory | Format-List"],
            check=False, capture_output=True, text=True, timeout=15,
        )
        for line in out.stdout.splitlines():
            if "FreePhysicalMemory" in line:
                return int(line.split(":")[1].strip()) / 1024**2
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def load_settings() -> Settings:
    home = Path(os.environ.get("MINIMAX_H3_HOME", ROOT / "data")).resolve()
    home.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock
    with FileLock(str(home / "config.lock")):
        path = home / "config.json"
        data = json.loads(path.read_text("utf-8")) if path.exists() else {}
        known = {f.name for f in Settings.__dataclass_fields__.values()}
        settings = Settings(home=home, **{k: v for k, v in data.items() if k in known})
        if not settings.token:
            settings.token = secrets.token_urlsafe(32)
        if not settings.gpu_uuid:
            matches = [g for g in gpu_inventory() if "RTX 3060" in g["name"]]
            if len(matches) == 1:
                settings.gpu_uuid = matches[0]["uuid"]
        settings.save()
        return settings


def select_gpu(settings: Settings):
    """Validate and pin the dedicated GPU before starting a native process."""
    matches = [g for g in gpu_inventory() if g["uuid"] == settings.gpu_uuid]
    if len(matches) != 1 or "RTX 3060" not in matches[0]["name"]:
        raise RuntimeError("Configured RTX 3060 UUID is unavailable. Run minimax-h3 doctor.")
    os.environ["CUDA_VISIBLE_DEVICES"] = settings.gpu_uuid
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return matches[0]


def sd_cli_binary() -> str | None:
    vendored = ROOT / "vendor" / "sd-cpp" / ("sd-cli.exe" if os.name == "nt" else "sd-cli")
    if vendored.is_file():
        return str(vendored)
    return shutil.which("sd-cli")


def sd_server_binary(override: str | None = None) -> str | None:
    if override:
        candidate = ROOT / override
        return str(candidate) if candidate.is_file() else None
    vendored = ROOT / "vendor" / "sd-cpp" / ("sd-server.exe" if os.name == "nt" else "sd-server")
    if vendored.is_file():
        return str(vendored)
    return shutil.which("sd-server")
