# MiniMax-H3 local (sd.cpp, RTX 3060)

Standalone local MiniMax-H3 video-and-audio generation for a 12 GiB RTX 3060
plus system RAM. Inference runs through stable-diffusion.cpp's native async
`sd-server` API. The default profile streams the full Q4 checkpoint. The
optional resident profile gives the DiT priority on the RTX 3060 and uses
disk-backed weights for the text encoder and VAEs. The service releases the
native process after each job by default.

## Layout

- `src/minimax_h3/` — queue server, CLI, MCP adapter, `sd-server` backend
- `vendor/sd-cpp/` — prebuilt Windows CUDA `sd-cli.exe` / `sd-server.exe` + CUDA runtime DLLs
- `data/models/` — GGUF weights (see below)
- `data/outputs/` — generated MP4s

## Weights (download with FDM — one URL per launch)

Download each file with Free Download Manager, then move it into place:

| File | Source | Destination |
|---|---|---|
| `minimax_h3_fl2va-Q4_K_M.gguf` (18.8 GB) | https://huggingface.co/leejet/MiniMax-H3-GGUF/resolve/main/minimax_h3_fl2va-Q4_K_M.gguf | `data/models/diffusion_models/` |
| `minimax_h3_ref2va-Q4_K_M.gguf` (18.8 GB) | https://huggingface.co/leejet/MiniMax-H3-GGUF/resolve/main/minimax_h3_ref2va-Q4_K_M.gguf | `data/models/diffusion_models/` (Ref2VA only) |
| `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` (18.2 GB) | https://huggingface.co/leejet/MiniMax-H3-GGUF/resolve/main/qwen3vl_32b_minimax_h3-Q4_K_M.gguf | `data/models/text_encoders/` |
| `minimax_h3_video_vae_fp16.safetensors` (5.2 GB) | https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors | `data/models/vae/` |
| `minimax_h3_audio_vae_fp32.safetensors` (0.6 GB) | https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors | `data/models/vae/` |

The pruned FL2VA GGUF (11.4 GB, `minimax_h3_fl2va_pruned-Q4_K_M.gguf`) is also
available in the same repo; the full 18.8 GB variant is used by default.
Run `minimax-h3 doctor` — it lists any missing weights.

## 480p residency experiments

Use the FL2VA pruned checkpoints for both `generate` and `fl2va`. The
[Unsloth FL2VA checkpoints](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/main)
include `minimax_h3_fl2va_pruned-Q2_K.gguf` (6.72 GB) and
`minimax_h3_fl2va_pruned-Q3_K.gguf` (8.76 GB). Q3 leaves less VRAM for
sampling workspace. Ref2VA needs a separate checkpoint and adapter.

With the Q2 checkpoint in `data/models/diffusion_models`, add these fields to
the existing `data/config.json` and restart the service.

```json
{
  "memory_profile": "resident",
  "diffusion_models": {
    "fl2va": "diffusion_models/minimax_h3_fl2va_pruned-Q2_K.gguf"
  },
  "diffusion_attention": "auto",
  "keep_warm": true
}
```

The profile uses memory-mapped files, an 11 GiB managed CUDA budget and a
14 GiB managed-weight RAM budget. Temporary host buffers and OS file cache
sit outside the RAM budget. Native graph segmentation is available when a
graph exceeds device memory. Check the `minimax_h3 compute buffer size` messages in
`sd-server.log` and a CUDA transfer trace to verify actual residency. The
video process sees only the configured RTX 3060 UUID.

Optional `text_encoder_model` and `video_vae_model` settings select other
component checkpoints. Paths are relative to `data/models` unless absolute or
an alternate `models_dir` is configured. `diffusion_attention` can be
`auto`, `flash`, `sage` or `sol`. Sol uses approximate attention and can
change output for the same seed. `attention_chunk_gib` controls attention-head
grouping. [Native H3 runtime options](https://github.com/leejet/stable-diffusion.cpp/blob/0a45f1e/docs/models/minimax_h3.md).

```powershell
python scripts/benchmark-480p.py --diffusion diffusion_models/minimax_h3_fl2va_pruned-Q2_K.gguf
```

The isolated benchmark generates two 864 × 480 clips with 124 frames on one
native process. Its JSON report, server log and videos go under
`data/benchmarks/`. The cold run uses a fresh server process and the warm run
uses a new prompt by default. `--same-prompt` measures conditioning-cache reuse.
Use `--cold-only` for a single checkpoint comparison.

These RTX 3060 runs used four Turbo steps and the Sol INT8 video VAE.

| FL2VA checkpoint | Cold | Warm, new prompt | Sampling per step, cold |
|---|---:|---:|---:|
| Pruned Q2_K with runtime LoRA | 193.7 s | 180.6 s | 38.9 s |
| Pruned Q3_K with runtime LoRA | 163.3 s | — | 34.3 s |
| Pruned Q2_K with offline Turbo merge | 151.0 s | 151.0 s | 30.8 s |
| Merged Q2_K with strict residency | 155.4 s | — | 31.6 s |
| Merged Q3_K with Q2_K gate/up projections | 143.1 s | — | 28.2 s |
| Merged Q2_K, strict cuBLAS, zero VAE overlap | 118.5 s | 117.3 s | 24.4 s |

The merged Q2 trace measured 13.3 GiB peak CUDA-pinned host memory and
recorded host-to-device traffic after the first step. Pruned Q3 with the
runtime adapter produced the cleanest sample. Both Q2 variants showed
streaking, and the mixed-precision re-quantization showed block artifacts.

For enforced residency, set `strict_residency` to `true` with
`memory_profile` set to `resident`. This runs the text encoder on CPU
with a 19 GiB managed-weight RAM budget and disables CUDA graph
segmentation. The DiT graph must fit on the RTX 3060. With the merged Q2
checkpoint, `diffusion_attention` set to `sol`,
`attention_chunk_gib` set to `0.03125`, and `reuse_cuda_buffers` set to
`false`, the strict run logged zero DiT weight evictions after the
initial upload. CUDA recorded about 6 MiB of host-to-device inputs per
later step and about 14 MiB peak CUDA-pinned host memory. This excludes
pageable and memory-mapped host memory. The video VAE used temporal tiling.

The optional cuBLAS build uses the same GGML revision as sd.cpp commit
`0a45f1e` and targets the RTX 3060's SM 8.6. It requires the CUDA 13 toolkit,
CMake, Ninja, and Visual Studio C++ Build Tools. The build creates a separate
native bundle under `vendor/sd-cpp-cublas-sm86`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-cublas-backend.ps1
python scripts/benchmark-480p.py --sd-server vendor/sd-cpp-cublas-sm86/sd-server.exe `
  --merged diffusion_models/minimax_h3_fl2va_pruned-turbo-Q2_K.gguf `
  --vae vae/minimax_h3_sol_vae_int8_convrot.safetensors --strict-residency `
  --attention sol --attention-chunk-gib 0.03125 --disable-cuda-buffer-reuse `
  --vae-temporal-overlap 0
```

The strict cuBLAS run loaded the DiT once per clip. CUDA captured no
subsequent weight-sized transfers and measured 13.9 MiB peak explicitly
pinned host memory. Zero temporal VAE overlap reduced seven decode windows
to four and can make tile boundaries visible.

These settings reproduce the speed experiment through the existing service
interfaces. The Q2 pilot showed visible streaking.

```json
{
  "keep_warm": true,
  "sd_server_path": "vendor/sd-cpp-cublas-sm86/sd-server.exe",
  "memory_profile": "resident",
  "strict_residency": true,
  "diffusion_models": {
    "fl2va": "diffusion_models/minimax_h3_fl2va_pruned-Q2_K.gguf"
  },
  "turbo_diffusion_models": {
    "fl2va": "diffusion_models/minimax_h3_fl2va_pruned-turbo-Q2_K.gguf"
  },
  "video_vae_model": "vae/minimax_h3_sol_vae_int8_convrot.safetensors",
  "diffusion_attention": "sol",
  "attention_chunk_gib": 0.03125,
  "reuse_cuda_buffers": false,
  "vae_temporal_overlap": 0
}
```

### Merge Turbo weights offline

Use the matching [pruned BF16 base](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models)
for a single quantization pass.

```powershell
python -m pip install -e ".[merge]"
python scripts/merge-turbo.py `
  --base data/models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors `
  --adapter data/models/loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors `
  --quant Q2_K `
  --output data/models/diffusion_models/minimax_h3_fl2va_pruned-turbo-Q2_K.gguf
```

Set `turbo_diffusion_models.fl2va` to the merged checkpoint path relative to
the models directory. Default requests use that checkpoint with the
four-step, shift-6 recipe and no runtime adapter. `--no-speed-lora` selects
the unmerged checkpoint and base schedule. The offline tool also accepts an
already-quantized pruned GGUF, which adds another lossy quantization pass.
Use `--mlp-fc1-quant Q2_K` with `--quant Q3_K` to test Q2 only on the
MLP gate/up weights.

## CLI

```powershell
minimax-h3 start      # start the queue server (detached; another agent can stop it)
minimax-h3 stop      # stop it (also stops sd-server if running)
minimax-h3 unload    # stop sd-server: free GPU VRAM and pinned RAM
minimax-h3 doctor    # sd-server, FFmpeg, RTX 3060 pinning, weights, LoRA, RAM headroom
minimax-h3 generate --prompt "A cat walks through a sunlit garden" --duration 5 --short-edge 480 --out out.mp4
minimax-h3 generate --prompt "..." --short-edge 360 --aspect-ratio 9:16 --duration 4
minimax-h3 generate --prompt "..." --short-edge 720p --aspect-ratio 16:9 --duration 5
minimax-h3 fl2va --prompt "..." --first-frame first.png --last-frame last.png
minimax-h3 ref2va --prompt "..." --reference ref.png
minimax-h3 status <job_id> | wait <job_id> | cancel <job_id> | download <job_id> --out out.mp4
```

Defaults are 480p, 16:9, 5 s (124 frames at 24 fps, the 5+17k frame
pattern), CFG 1.0, CPU RNG. The service binds to 127.0.0.1:8766 and a
per-job `sd-server` to 127.0.0.1:8767, both authenticated with the bearer
token in `data/config.json` (`port`, `server_port`).

## Resolutions and aspect ratios

`--short-edge` accepts any value from 128 to 1080 (for example `360`, `480`,
`720`, `768`, or `360p`/`720p` shorthand) and `--aspect-ratio` accepts
`16:9`, `9:16`, `1:1`, `4:3`, `3:4` (plus `auto` for `fl2va`, which takes the
first frame's size). MiniMax-H3 needs both dimensions to be multiples of 32,
so requested sizes snap **up** to the next multiple of 32 and the job result
reports the exact `width` × `height` written:

| Request | Output |
|---|---|
| 360p 16:9 | 640 × 384 |
| 360p 9:16 | 384 × 640 |
| 480p 16:9 | 864 × 480 |
| 480p 9:16 | 480 × 864 |
| 720p 16:9 | 1280 × 736 |
| 720p 9:16 | 736 × 1280 |
| 768p 16:9 | 1376 × 768 |

The same fields are on `POST /v1/jobs` (`short_edge`, `aspect_ratio`) and the
MCP tools. 360p is the cheap draft tier; 720p/768p cost roughly 2–3× the
sampling time of 480p.

## Speed LoRA (LightX2V MiniMax-H3 Turbo)

Drop the ComfyUI-format BF16 adapter into `data/models/loras/` and the
backend picks it up automatically (`minimax-h3 doctor` lists it under
`speed_lora`). No reload or config edit needed; the LoRA applies to `t2va`
and `fl2va` (FL2VA transformer) and a separate file applies to `ref2va`.

| Task | File in `data/models/loras/` |
|---|---|
| `t2va`, `fl2va` | `minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors` (1.96 GB) |
| `ref2va` | `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` (1.96 GB) |

Source: https://huggingface.co/lightx2v/Minimax-h3-Turbo

When a matching adapter or merged checkpoint is available the job runs **4 Euler steps with flow shift 6**
(the distillation recipe) instead of 20 steps with shift 12. Measured on this
RTX 3060 at 480p / 124 frames (5 s):

| | Base (20 steps, shift 12) | Turbo LoRA, cold job (default) | Turbo LoRA, warm server (`keep_warm`) |
|---|---|---|---|
| Sampling | ~968 s (first step ~352 s + 19 × 32.4 s) | 471–667 s | ~150 s (4 × ~37.6 s) |
| Whole clip | ~21 min | 12–17 min (load-dominated) | **~3.0 min** |
| GPU power / energy | ~166 W sustained while sampling | 34–48 W average, 6.9–12 Wh | — |
| Max GPU temp | 81 °C | 70–78 °C | — |
| After the job | VRAM + RAM freed | VRAM + RAM freed | ~41 GiB RAM pinned until `unload` |

Cold job = one `sd-server` process per job, stopped when the job ends (the
default here, so VRAM and RAM return to other workloads). Warm = second
consecutive clip on a `keep_warm` server, measured at 178.5 s. Two consecutive
cold runs measured on this machine: 360p 9:16 / 90 frames → 715.6 s (35.2 W
average, 6.85 Wh, 70 °C max); 480p 16:9 / 90 frames → 1025.8 s (34.5 W, 9.79 Wh,
74 °C max). Both left the 3060 at 0 MiB VRAM, no `sd-server` process, and
~48 GB free RAM after completion.

The 80 °C region is still touched briefly during sampling, but for roughly a
quarter of the time, and total energy drops about 3.5×. Explicit flags still win:

```powershell
minimax-h3 generate --prompt "..." --steps 8              # keep the LoRA, override steps
minimax-h3 generate --prompt "..." --no-speed-lora        # base 20-step / shift 12 run
```

Each job result records `num_inference_steps`, `flow_shift`, `speed_lora`,
`elapsed_seconds`, `avg_gpu_power_w`, `gpu_energy_wh` and `max_gpu_temp_c`
(sampled from `nvidia-smi` every 5 s during the run).

## Server process, memory and `unload`

Each job runs through one `sd-server.exe` process (`server_port`, default
8767), started on demand before generation and **stopped as soon as the job
ends** — success, failure or cancel. That returns GPU VRAM to ~0 and releases
the native process's system RAM, leaving the machine free for other workloads
(an LLM on the second GPU plus system RAM). The FastAPI service itself never
touches CUDA, so an idle service uses no VRAM.

- `minimax-h3 unload` (or `POST /admin/unload`, MCP `unload_video_gpu`) stops
  any live `sd-server` and sweeps a stale `sd-server.pid`; normally a no-op
  because every job cleans up after itself.
- While a job runs, sd-server's real stages drive job progress: `loading` →
  `generating` (step N of M) → `decoding` → `encoding`; cancel goes through
  `POST /sdcpp/v1/jobs/{id}/cancel` and the server waits for the native job to
  settle before the next queued clip starts.
- `"keep_warm": true` in `data/config.json` keeps sd-server alive between jobs
  instead. Memory stays available to the native process until
  `minimax-h3 unload` or `minimax-h3 stop`. Default is `false`.
- The per-job server log is appended to `data/sd-server.log`.

## MCP

`minimax-h3 mcp` runs a stdio MCP adapter with `generate_video`, `fl2va_video`,
`ref2va_video`, `upload_media`, `get_video_job`, `wait_video_job`,
`cancel_video_job`, `video_service_status`, `unload_video_gpu`. Register it
with `minimax-h3 register claude-code|gemini|codex`, or
`minimax-h3 install-cli` to put `minimax-h3` on PATH.

## Notes

- `--offload-to-cpu` needs roughly 40+ GiB of free system RAM for the full
  weight set; `doctor` checks a 16 GiB floor.
- The RTX 3060 is pinned by UUID (`CUDA_VISIBLE_DEVICES`); `select_gpu`
  refuses any other card.
- MP4 muxing needs FFmpeg: set `SD_FFMPEG_PATH` to `ffmpeg.exe` or keep it
  on `PATH` (also checked: `C:\ffmpeg\bin\ffmpeg.exe`). `doctor` reports it.
- Generated clips are MP4 with embedded audio (video + audio VAE, 32 kHz stereo).

## Installation

1. Install Python 3.12, an NVIDIA driver, and FFmpeg. This project was tested on Windows with a 12 GiB RTX 3060 and ample system RAM.
2. Clone this repository and run `powershell -ExecutionPolicy Bypass -File scripts/setup.ps1`, then activate the environment with `.\.venv\Scripts\Activate.ps1`.
3. Obtain a compatible Windows CUDA build of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) with its runtime DLLs and place it in `vendor/sd-cpp/` so that `sd-server.exe` is present. The binaries are not included in this repository.
4. Download the weights listed below into the indicated directories. Model files, runtime data and generated outputs are not included in Git.
5. Run `minimax-h3 doctor`, then `minimax-h3 start` and submit a generation job using the CLI examples below.

For development, install test dependencies with `python -m pip install -e ".[test]"` and run `python -m pytest`.
