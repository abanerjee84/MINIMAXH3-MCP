from minimax_h3.config import Settings, select_gpu


def test_settings_defaults():
    s = Settings(home="/tmp/h3")
    assert s.port == 8766
    assert s.url == "http://127.0.0.1:8766"
    assert s.server_port == 8767
    assert s.server_url == "http://127.0.0.1:8767"
    assert s.keep_warm is False


def test_select_gpu_rejects_wrong_card(monkeypatch):
    monkeypatch.setattr(
        "minimax_h3.config.gpu_inventory",
        lambda: [{"uuid": "GPU-x", "name": "NVIDIA GeForce RTX 5060 Ti", "total_mib": 16310, "free_mib": 15000}],
    )
    import pytest
    with pytest.raises(RuntimeError):
        select_gpu(Settings(home="/tmp/h3", gpu_uuid="GPU-x"))


def test_select_gpu_pins_uuid(monkeypatch):
    import os
    monkeypatch.setattr(
        "minimax_h3.config.gpu_inventory",
        lambda: [{"uuid": "GPU-1fbff0da-1530-2c25-e1df-4f00ecd1601b", "name": "NVIDIA GeForce RTX 3060",
                  "total_mib": 12288, "free_mib": 11952}],
    )
    select_gpu(Settings(home="/tmp/h3", gpu_uuid="GPU-1fbff0da-1530-2c25-e1df-4f00ecd1601b"))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-1fbff0da-1530-2c25-e1df-4f00ecd1601b"
