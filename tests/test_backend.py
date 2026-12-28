import base64
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from minimax_h3.backend import (
    BASE_FLOW_SHIFT,
    BASE_STEPS,
    TURBO_FLOW_SHIFT,
    TURBO_LORA_FILES,
    TURBO_STEPS,
    SdCppBackend,
    dimensions_for,
    frame_count_for,
    log_error_lines,
    map_progress,
    summarize_telemetry,
)
from minimax_h3.config import Settings
from minimax_h3.schema import VideoRequest


def test_dimensions_480p_16_9():
    assert dimensions_for(480, "16:9") == (864, 480)
    assert dimensions_for(480, "9:16") == (480, 864)
    assert dimensions_for(480, "1:1") == (480, 480)
    assert dimensions_for(480, "4:3") == (640, 480)
    assert dimensions_for(480, "3:4") == (480, 640)


def test_dimensions_custom_short_edges_snap_to_32():
    # 360p: 640x360 -> height snaps up to 384
    assert dimensions_for(360, "16:9") == (640, 384)
    assert dimensions_for(360, "9:16") == (384, 640)
    # 720p: 1280x720 -> height snaps up to 736
    assert dimensions_for(720, "16:9") == (1280, 736)
    assert dimensions_for(720, "9:16") == (736, 1280)
    # 768p H3 tier
    assert dimensions_for(768, "16:9") == (1376, 768)
    for w, h in (dimensions_for(360, "16:9"), dimensions_for(720, "9:16"), dimensions_for(720, "16:9")):
        assert w % 32 == 0 and h % 32 == 0


def test_dimensions_auto_needs_a_first_frame(tmp_path):
    with pytest.raises(ValueError):
        dimensions_for(480, "auto")
    frame = tmp_path / "first.png"
    from PIL import Image
    Image.new("RGB", (500, 300)).save(frame)
    assert dimensions_for(480, "auto", frame) == (512, 320)


def test_frame_count_is_5_plus_17k():
    assert frame_count_for(5.0) == 124  # 5 + 17*7
    assert frame_count_for(2.0) == 56   # 5 + 17*3
    assert frame_count_for(4.0) == 90  # nearest 5+17k to 96 frames


def test_t2va_job_body_without_lora(tmp_path):
    backend = SdCppBackend(Settings(home=tmp_path))
    req = VideoRequest.model_validate({"prompt": "a cat"})
    plan = backend.resolve_plan(req)
    body = backend._job_body(req, plan, 864, 480)
    assert body["prompt"] == "a cat"
    assert (body["width"], body["height"]) == (864, 480)
    assert body["video_frames"] == 124
    assert body["fps"] == 24
    assert body["seed"] == 1101
    assert body["lora"] == []
    assert body["output_format"] == "mp4"
    sp = body["sample_params"]
    assert sp["sample_method"] == "euler"
    assert sp["sample_steps"] == BASE_STEPS
    assert sp["flow_shift"] == BASE_FLOW_SHIFT
    assert sp["guidance"] == {"txt_cfg": 1.0}


def _install_lora(home: Path, task: str = "t2va") -> Path:
    loras = home / "models" / "loras"
    loras.mkdir(parents=True, exist_ok=True)
    name = TURBO_LORA_FILES["ref2va" if task == "ref2va" else "fl2va"]
    path = loras / name
    path.write_bytes(b"fake-lora")
    return path


def test_turbo_lora_defaults_to_4_steps_shift_6(tmp_path):
    lora = _install_lora(tmp_path)
    backend = SdCppBackend(Settings(home=tmp_path))
    req = VideoRequest.model_validate({"prompt": "a cat"})
    plan = backend.resolve_plan(req)
    body = backend._job_body(req, plan, 864, 480)
    assert plan["steps"] == TURBO_STEPS == 4
    assert plan["flow_shift"] == TURBO_FLOW_SHIFT == 6.0
    assert body["sample_params"]["sample_steps"] == 4
    assert body["sample_params"]["flow_shift"] == 6.0
    assert body["lora"] == [{"path": lora.name, "multiplier": 1.0}]


def test_speed_lora_false_uses_base_schedule(tmp_path):
    _install_lora(tmp_path)
    backend = SdCppBackend(Settings(home=tmp_path))
    req = VideoRequest.model_validate({"prompt": "a cat", "speed_lora": False})
    plan = backend.resolve_plan(req)
    body = backend._job_body(req, plan, 864, 480)
    assert body["lora"] == []
    assert body["sample_params"]["sample_steps"] == BASE_STEPS
    assert body["sample_params"]["flow_shift"] == 12.0


def test_explicit_steps_and_flow_shift_override_turbo(tmp_path):
    _install_lora(tmp_path)
    backend = SdCppBackend(Settings(home=tmp_path))
    req = VideoRequest.model_validate({"prompt": "a cat", "num_inference_steps": 8, "flow_shift": 4.5})
    plan = backend.resolve_plan(req)
    body = backend._job_body(req, plan, 864, 480)
    assert body["sample_params"]["sample_steps"] == 8
    assert body["sample_params"]["flow_shift"] == 4.5
    assert body["lora"]


def test_merged_turbo_selects_checkpoint_without_a_runtime_adapter(tmp_path):
    lora = _install_lora(tmp_path)
    base = "diffusion_models/fl2va-q2.gguf"
    merged = "diffusion_models/fl2va-turbo-q2.gguf"
    backend = SdCppBackend(Settings(
        home=tmp_path, diffusion_models={"fl2va": base}, turbo_diffusion_models={"fl2va": merged},
    ))
    req = VideoRequest(prompt="a cat")
    plan = backend.resolve_plan(req)
    assert plan["diffusion"] == tmp_path / "models" / merged
    assert (plan["steps"], plan["flow_shift"]) == (TURBO_STEPS, TURBO_FLOW_SHIFT)
    assert backend._job_body(req, plan, 864, 480)["lora"] == []
    base_plan = backend.resolve_plan(VideoRequest(prompt="a cat", speed_lora=False))
    assert base_plan["diffusion"] == tmp_path / "models" / base
    assert (base_plan["steps"], base_plan["flow_shift"]) == (BASE_STEPS, BASE_FLOW_SHIFT)
    assert lora.is_file()


def test_resident_argv_uses_single_cuda_device_and_managed_ram(tmp_path):
    settings = Settings(home=tmp_path, memory_profile="resident", diffusion_attention="sol")
    backend = SdCppBackend(settings)
    argv = backend._server_argv("fl2va", tmp_path / "q2.gguf")
    assert argv[argv.index("--diffusion-model") + 1] == str(tmp_path / "q2.gguf")
    assert argv[argv.index("--backend") + 1] == "cuda0"
    assert argv[argv.index("--params-backend") + 1] == "disk,diffusion=cuda0"
    assert argv[argv.index("--attn-type") + 1] == "diffusion=sol"
    assert argv[argv.index("--max-vram") + 1] == "11"
    assert float(argv[argv.index("--max-ram") + 1]) < 20
    assert "--offload-to-cpu" not in argv


def test_strict_residency_runs_encoder_on_cpu_and_disables_graph_segmentation(tmp_path):
    alternate = tmp_path / "sd-server.exe"
    alternate.touch()
    backend = SdCppBackend(Settings(
        home=tmp_path, memory_profile="resident", strict_residency=True,
        sd_server_path=str(alternate), vae_temporal_overlap=0,
    ))
    argv = backend._server_argv("fl2va")
    assert argv[0] == str(alternate)
    assert argv[argv.index("--backend") + 1] == "cuda0,te=cpu"
    assert argv[argv.index("--params-backend") + 1] == "disk,te=cpu,diffusion=cuda0"
    assert argv[argv.index("--segmented-compute") + 1] == "off"
    assert float(argv[argv.index("--max-ram") + 1]) < 20
    assert "--temporal-tiling" in argv
    assert argv[argv.index("--extra-tiling-args") + 1] == "temporal_tile_overlap=0"


def test_warm_server_switches_between_base_and_merged_checkpoint(tmp_path, monkeypatch):
    backend = SdCppBackend(Settings(home=tmp_path, keep_warm=True))
    base = tmp_path / "base.gguf"
    merged = tmp_path / "turbo.gguf"
    backend._process = Mock()
    backend._process.poll.return_value = None
    backend._family = "fl2va"
    backend._diffusion = base
    monkeypatch.setattr(backend, "server_healthy", lambda: True)
    start = Mock()
    monkeypatch.setattr(backend, "_start_locked", start)
    backend.ensure_server("fl2va", base)
    start.assert_not_called()
    backend.ensure_server("fl2va", merged)
    start.assert_called_once_with("fl2va", merged)


def test_ref2va_uses_its_own_lora_file_and_ref_images(tmp_path):
    lora = _install_lora(tmp_path, "ref2va")
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"\x89PNG\r\n")
    backend = SdCppBackend(Settings(home=tmp_path))
    req = VideoRequest.model_validate({
        "prompt": "a cat", "task": "ref2va",
        "conditions": [{"type": "image", "uri": f"file:///{ref.as_posix()}", "role": "reference"}],
    })
    plan = backend.resolve_plan(req)
    body = backend._job_body(req, plan, 864, 480)
    assert body["lora"] == [{"path": lora.name, "multiplier": 1.0}]
    assert len(body["ref_images"]) == 1
    assert body["ref_images"][0].startswith("data:image/png;base64,")
    assert base64.b64decode(body["ref_images"][0].split(",", 1)[1]) == b"\x89PNG\r\n"


def test_fl2va_maps_keyframes_to_init_and_end_image(tmp_path):
    first = tmp_path / "first.png"
    last = tmp_path / "last.png"
    first.write_bytes(b"first")
    last.write_bytes(b"last")
    backend = SdCppBackend(Settings(home=tmp_path))
    req = VideoRequest.model_validate({
        "prompt": "a cat", "task": "fl2va", "aspect_ratio": "auto",
        "conditions": [
            {"type": "image", "uri": f"file:///{first.as_posix()}", "role": "keyframe", "frame_index": 0},
            {"type": "image", "uri": f"file:///{last.as_posix()}", "role": "keyframe", "frame_index": -1},
        ],
    })
    plan = backend.resolve_plan(req)
    body = backend._job_body(req, plan, 864, 480)
    assert body["init_image"].startswith("data:image/png;base64,")
    assert body["end_image"].startswith("data:image/png;base64,")
    assert "ref_images" not in body


def test_server_argv(tmp_path):
    lora = _install_lora(tmp_path)
    settings = Settings(home=tmp_path, server_port=8899, token="secret", gpu_uuid="GPU-x")
    backend = SdCppBackend(settings)
    argv = backend._server_argv("fl2va")
    assert argv[0].endswith(("sd-server.exe", "sd-server"))
    assert argv[argv.index("--listen-port") + 1] == "8899"
    assert argv[argv.index("--diffusion-model") + 1].endswith("minimax_h3_fl2va-Q4_K_M.gguf")
    assert argv[argv.index("--lora-model-dir") + 1] == str(lora.parent)
    assert argv[argv.index("--weight-residency-ttl") + 1] == "-1"
    assert argv[argv.index("--api-key") + 1] == "secret"
    assert "--offload-to-cpu" in argv
    ref_argv = backend._server_argv("ref2va")
    assert ref_argv[ref_argv.index("--diffusion-model") + 1].endswith("minimax_h3_ref2va-Q4_K_M.gguf")


def test_map_progress():
    assert map_progress({"stage": "loading", "completed": 1, "total": 1}) == ("loading", 5)
    assert map_progress({"stage": "sampling", "completed": 1, "total": 4}) == ("generating", 27)
    assert map_progress({"stage": "sampling", "completed": 4, "total": 4}) == ("generating", 80)
    assert map_progress({"stage": "tiling", "completed": 2, "total": 8}) == ("decoding", 85)
    assert map_progress({"stage": "audio_decode"}) == ("decoding", 85)
    assert map_progress({"stage": "encoding", "detail": "video"}) == ("encoding", 95)
    assert map_progress({}) == ("generating", 50)


def test_generate_unloads_after_every_job_by_default(tmp_path, monkeypatch):
    backend = SdCppBackend(Settings(home=tmp_path))
    calls = []
    monkeypatch.setattr(backend, "ensure_server", Mock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(backend, "unload", lambda: calls.append("unload"))

    def progress(stage, pct):
        pass

    with pytest.raises(RuntimeError):
        backend.generate(VideoRequest.model_validate({"prompt": "x"}), "job1", progress, threading.Event())
    assert calls == ["unload"]


def test_generate_keeps_server_when_keep_warm(tmp_path, monkeypatch):
    backend = SdCppBackend(Settings(home=tmp_path, keep_warm=True))
    calls = []
    monkeypatch.setattr(backend, "ensure_server", Mock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(backend, "unload", lambda: calls.append("unload"))
    with pytest.raises(RuntimeError):
        backend.generate(VideoRequest.model_validate({"prompt": "x"}), "job1", lambda *a: None, threading.Event())
    assert calls == []


def test_log_error_lines(tmp_path):
    log = tmp_path / "sd-server.log"
    log.write_text(
        "[I] sampling started\n[E] media I/O failed: mp4 requires FFmpeg\n|====> 1/4\r[E] Failed to save\n",
        encoding="utf-8",
    )
    assert log_error_lines(log) == [
        "[E] media I/O failed: mp4 requires FFmpeg",
        "[E] Failed to save",
    ]
    assert log_error_lines(tmp_path / "missing.log") == []


def test_summarize_telemetry():
    assert summarize_telemetry([], 10.0) == (None, None)
    avg_power, energy_wh = summarize_telemetry([(0.0, 100.0), (10.0, 200.0)], 20.0)
    assert avg_power == 150.0
    assert energy_wh == 0.42
