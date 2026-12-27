# MiniMax-H3 local (sd.cpp, RTX 3060)

Standalone local MiniMax-H3 video-and-audio generation for a 12 GiB RTX 3060
plus system RAM. No SGLang, no ComfyUI, no Linux: inference runs through
`sd-server` (stable-diffusion.cpp's native async API) with `--offload-to-cpu`,
which streams the GGUF weights from RAM into VRAM per layer. One `sd-server`
process is started per job and stopped when the job ends, so GPU memory and the
pinned system RAM are always free between runs.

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

The pruned FL2VA GGUF (11.4 GB, `minimax_h3_fl2va-Q4_K_M-...`) is also
available in the same repo; the full 18.8 GB variant is used by default.
Run `minimax-h3 doctor` — it lists any missing weights.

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

When a matching file exists the job runs **4 Euler steps with flow shift 6**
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
the ~41 GiB of pinned system RAM, leaving the machine free for other workloads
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
  instead (next clip ~3 min instead of ~13–15 min cold), at the cost of the
  ~41 GiB RAM staying pinned until `minimax-h3 unload` or `minimax-h3 stop`.
  Default is `false`.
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
