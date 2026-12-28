"""Run two 480p jobs on one isolated MiniMax-H3 backend and record timings."""

import argparse
import json
import os
import re
import socket
import threading
import time
from dataclasses import replace
from datetime import datetime

from filelock import FileLock

from minimax_h3.backend import SdCppBackend
from minimax_h3.config import load_settings
from minimax_h3.schema import VideoRequest

PROMPTS = (
    ("A small red rowboat drifts across a quiet lake at dawn, wide static shot. "
     "Natural sound of rippling water and a light breeze."),
    ("A small blue rowboat drifts across a quiet lake at dawn, wide static shot. "
     "Natural sound of rippling water and a light breeze."),
)


def run_job(backend, label, prompt):
    start = time.monotonic()
    stages = {}
    log = backend.log_path()
    log_offset = log.stat().st_size if log.exists() else 0

    def progress(stage, percent):
        if stage not in stages:
            stages[stage] = round(time.monotonic() - start, 2)
            print(label, stage, stages[stage], flush=True)

    result = backend.generate(VideoRequest(prompt=prompt), label, progress, threading.Event())
    end_to_end = round(time.monotonic() - start, 2)
    with log.open("rb") as file:
        file.seek(log_offset)
        native_log = file.read().decode("utf-8", errors="replace")
    sampling = re.search(r"\bsample completed in ([\d.]+)\s*s", native_log)
    segments = re.findall(r"minimax_h3 compute buffer size: .*?peak across (\d+) segment", native_log)
    # Discard first-step evictions, which can include the outgoing encoder.
    steady_sampling = re.search(r"\|\s*1/\d+\s+-.*?(?=\bsample completed in)", native_log, re.DOTALL)
    evictions = (
        re.findall(r"weight residency released ([\d.]+) MiB of weights from CUDA0", steady_sampling[0])
        if steady_sampling else []
    )
    return {
        "run": label,
        "wall_seconds": end_to_end,
        "sampling_wall_seconds": float(sampling[1]) if sampling else None,
        "average_sampling_step_seconds": round(float(sampling[1]) / result["num_inference_steps"], 2)
        if sampling else None,
        "diffusion_segments_logged": [int(count) for count in segments],
        "logged_weight_eviction_mib_after_step_one": round(sum(map(float, evictions)), 2)
        if steady_sampling and backend.settings.memory_profile == "resident" else None,
        "stage_start_seconds": stages,
        "result": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diffusion", help="Unmerged FL2VA checkpoint, relative to the models directory")
    parser.add_argument("--merged", help="Merged FL2VA checkpoint, relative to the models directory")
    parser.add_argument("--sd-server", help="Alternate native server executable, relative to the project root")
    parser.add_argument("--vae", help="Video VAE path, relative to the models directory")
    parser.add_argument("--vae-temporal-overlap", type=int, help="Video VAE overlap in latent frames")
    parser.add_argument("--text-encoder", help="Text encoder path, relative to the models directory")
    parser.add_argument("--attention", choices=("auto", "flash", "sage", "sol"), default="auto")
    parser.add_argument("--attention-chunk-gib", type=float)
    parser.add_argument("--disable-cuda-buffer-reuse", action="store_true")
    parser.add_argument("--profile", choices=("resident", "streamed"), default="resident")
    parser.add_argument("--strict-residency", action="store_true")
    parser.add_argument("--same-prompt", action="store_true")
    parser.add_argument("--cold-only", action="store_true")
    args = parser.parse_args()
    current = load_settings()
    home = current.home / "benchmarks" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    home.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    settings = replace(
        current,
        home=home,
        models_dir=str((current.home / (current.models_dir or "models")).resolve()),
        sd_server_path=args.sd_server or current.sd_server_path,
        server_port=port,
        keep_warm=True,
        memory_profile=args.profile,
        strict_residency=args.strict_residency,
        diffusion_models={"fl2va": args.diffusion} if args.diffusion else current.diffusion_models,
        turbo_diffusion_models={"fl2va": args.merged} if args.merged else (
            {} if args.diffusion else current.turbo_diffusion_models
        ),
        video_vae_model=args.vae or current.video_vae_model,
        vae_temporal_overlap=args.vae_temporal_overlap
        if args.vae_temporal_overlap is not None else current.vae_temporal_overlap,
        text_encoder_model=args.text_encoder or current.text_encoder_model,
        diffusion_attention=args.attention,
        attention_chunk_gib=args.attention_chunk_gib,
        reuse_cuda_buffers=False if args.disable_cuda_buffer_reuse else current.reuse_cuda_buffers,
    )
    backend = SdCppBackend(settings)
    plan = backend.resolve_plan(VideoRequest(prompt=PROMPTS[0]))
    print(home, flush=True)
    print("Checkpoint:", plan["diffusion"], flush=True)
    results = []
    with FileLock(str(home.parent / "gpu-benchmark.lock")):
        try:
            runs = ("cold",) if args.cold_only else ("cold", "warm")
            for index, label in enumerate(runs):
                results.append(run_job(backend, label, PROMPTS[0 if args.same_prompt else index]))
                report = {
                    "profile": settings.memory_profile, "attention": settings.diffusion_attention,
                    "strict_residency": settings.strict_residency,
                    "sd_server_path": settings.sd_server_path,
                    "attention_chunk_gib": settings.attention_chunk_gib,
                    "reuse_cuda_buffers": settings.reuse_cuda_buffers if settings.reuse_cuda_buffers is not None
                    else os.getenv("GGML_CUDA_REUSE_BUFFERS") != "0",
                    "diffusion": str(plan["diffusion"]),
                    "video_vae": str(backend._model_paths("fl2va")["vae"]),
                    "vae_temporal_overlap": settings.vae_temporal_overlap,
                    "runs": results,
                }
                (home / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(json.dumps(results[-1]), flush=True)
        finally:
            backend.unload()


if __name__ == "__main__":
    main()
