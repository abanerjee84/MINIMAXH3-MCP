from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
from filelock import FileLock

from .config import ROOT, load_settings
from .install import install_cli, register_codex, register_json


def _print(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _start(settings):
    from .client import Client
    client = Client(settings, autostart=False)
    if client.reachable():
        return {"status": "already_running", "url": settings.url}
    with FileLock(str(settings.home / "startup.lock"), timeout=25):
        if client.reachable():
            return {"status": "already_running", "url": settings.url}
        env = os.environ.copy()
        env["MINIMAX_H3_HOME"] = str(settings.home)
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        with (settings.home / "service.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-P", "-m", "minimax_h3", "serve"],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                cwd=ROOT, creationflags=flags, start_new_session=os.name != "nt")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if client.reachable():
                return {"status": "started", "url": settings.url, "pid": process.pid}
            if process.poll() is not None:
                break
            time.sleep(0.2)
        raise RuntimeError(f"Service did not start. See {settings.home / 'service.log'}")


def _stop(settings):
    try:
        with httpx.Client(base_url=settings.url, timeout=10, trust_env=False,
                          headers={"Authorization": "Bearer " + settings.token}) as http:
            response = http.post("/admin/shutdown")
            if response.is_error:
                return {"status": "error", "detail": response.text[:500]}
            return response.json()
    except httpx.HTTPError:
        return {"status": "not_running"}


def _doctor(settings):
    from .backend import SdCppBackend
    return SdCppBackend(settings).readiness()


def _short_edge(value: str) -> int:
    text = str(value).strip().lower().removesuffix("p")
    try:
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a short edge like 360, 480, 720 or '720p', got {value!r}") from exc


def _unload(settings):
    from .backend import stop_orphan_server
    from .client import Client
    client = Client(settings, autostart=False)
    if client.reachable():
        try:
            return client.unload()
        except RuntimeError as exc:
            return {"status": "error", "detail": str(exc)}
    return {"status": "not_running", "orphan_stopped": stop_orphan_server(settings.home)}


def _submit(settings, data, out):
    from .client import Client
    result = Client(settings).submit(data)
    job_id = result.get("job_id") or result.get("id")
    print(f"job_id: {job_id}")
    final = Client(settings).wait(job_id)
    if out and final["status"] == "succeeded":
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.resolve() != Path(final["result"]["video_path"]).resolve():
            path.write_bytes(Client(settings).video(job_id))
    return final


def main(argv=None):
    settings = load_settings()
    parser = argparse.ArgumentParser(prog="minimax-h3", description="Local MiniMax-H3 video and audio generation on the RTX 3060")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="Run the queue server in the foreground")
    sub.add_parser("start", help="Start the queue server detached (another agent can start/stop it)")
    sub.add_parser("stop", help="Stop the queue server started by start")
    sub.add_parser("unload", help="Stop sd-server and free the GPU VRAM and pinned RAM")
    sub.add_parser("doctor", help="Check sd-server, FFmpeg, RTX 3060 pinning, weights, Turbo LoRA and RAM headroom")

    def prompt_args(c):
        g = c.add_mutually_exclusive_group(required=True)
        g.add_argument("--prompt")
        g.add_argument("--prompt-file")
        c.add_argument("--short-edge", type=_short_edge, default=480,
                       help="short edge: 360, 480, 720, 768 ... or '360p' style; dimensions snap up to multiples of 32")
        c.add_argument("--aspect-ratio", default="16:9", choices=["16:9", "9:16", "1:1", "4:3", "3:4", "auto"])
        c.add_argument("--duration", type=float, default=5.0)
        c.add_argument("--steps", type=int, default=None,
                       help="sampling steps (default: 4 with the LightX2V Turbo LoRA, else 20)")
        c.add_argument("--no-speed-lora", dest="speed_lora", action="store_false",
                       help="disable the LightX2V Turbo LoRA and run the base model")
        c.add_argument("--seed", type=int, default=-1)
        c.add_argument("--client-request-id", default="")
        c.add_argument("--out", default="")

    gen = sub.add_parser("generate", help="Text-to-video-and-audio (T2VA)")
    prompt_args(gen)
    fl2va = sub.add_parser("fl2va", help="First/last-frame video-and-audio (FL2VA)")
    prompt_args(fl2va)
    fl2va.add_argument("--first-frame", required=True)
    fl2va.add_argument("--last-frame", default="")
    fl2va.set_defaults(aspect_ratio="auto")
    ref = sub.add_parser("ref2va", help="Reference-conditioned video-and-audio (Ref2VA)")
    prompt_args(ref)
    ref.add_argument("--reference", required=True)
    ref.add_argument("--kind", default="image", choices=["image", "video"])

    status = sub.add_parser("status", help="Get one job")
    status.add_argument("job_id")
    wait = sub.add_parser("wait", help="Wait for one job")
    wait.add_argument("job_id")
    cancel = sub.add_parser("cancel", help="Cancel one job")
    cancel.add_argument("job_id")
    dl = sub.add_parser("download", help="Download a finished video")
    dl.add_argument("job_id")
    dl.add_argument("--out", required=True)

    sub.add_parser("mcp", help="Run the stdio MCP adapter")
    sub.add_parser("install-cli", help="Install minimax-h3 on PATH")
    reg = sub.add_parser("register", help="Register the MCP adapter")
    reg.add_argument("harness", choices=["claude-code", "gemini", "codex"])
    reg.add_argument("--path", default="")

    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from .service import run_server
            run_server()
        elif args.command == "start":
            _print(_start(settings))
        elif args.command == "stop":
            _print(_stop(settings))
        elif args.command == "unload":
            _print(_unload(settings))
        elif args.command == "doctor":
            _print(_doctor(settings))
        elif args.command == "mcp":
            from .mcp_adapter import run_mcp
            run_mcp()
        elif args.command == "install-cli":
            _print(install_cli(settings))
        elif args.command == "register":
            path = Path(args.path) if args.path else None
            if args.harness == "codex":
                _print(register_codex(settings, path))
            else:
                _print(register_json(settings, args.harness, path))
        elif args.command in {"generate", "fl2va", "ref2va"}:
            prompt = args.prompt or Path(args.prompt_file).read_text(encoding="utf-8").strip()
            data = {"prompt": prompt, "task": {"generate": "t2va", "fl2va": "fl2va", "ref2va": "ref2va"}[args.command],
                    "short_edge": args.short_edge, "aspect_ratio": args.aspect_ratio,
                    "duration_seconds": args.duration, "num_inference_steps": args.steps,
                    "speed_lora": args.speed_lora,
                    "seed": None if args.seed == -1 else args.seed, "client_request_id": args.client_request_id or None}
            if args.command == "fl2va":
                conditions = []
                for path, index in [(args.first_frame, 0), (args.last_frame, -1)]:
                    if path:
                        src = Path(path).resolve()
                        dest = settings.home / "inputs" / (src.stem + src.suffix.lower())
                        if dest != src and not dest.exists():
                            shutil.copyfile(src, dest)
                        conditions.append({"type": "image", "uri": f"file:///{dest.as_posix()}", "role": "keyframe", "frame_index": index})
                data["conditions"] = conditions
            elif args.command == "ref2va":
                src = Path(args.reference).resolve()
                dest = settings.home / "inputs" / (src.stem + src.suffix.lower())
                if dest != src and not dest.exists():
                    shutil.copyfile(src, dest)
                data["conditions"] = [{"type": "image" if args.kind == "image" else "video",
                                       "uri": f"file:///{dest.as_posix()}", "role": "reference"}]
            _print(_submit(settings, data, args.out))
        elif args.command == "status":
            from .client import Client
            _print(Client(settings).job(args.job_id))
        elif args.command == "wait":
            from .client import Client
            _print(Client(settings).wait(args.job_id))
        elif args.command == "cancel":
            from .client import Client
            _print(Client(settings).cancel(args.job_id))
        elif args.command == "download":
            from .client import Client
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(Client(settings).video(args.job_id))
            _print({"saved": str(path)})
    except (RuntimeError, TimeoutError, ValueError, KeyError, OSError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    return 0
