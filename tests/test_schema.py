import pytest

from minimax_h3.schema import VideoRequest


def test_defaults_are_480p_5s():
    req = VideoRequest.model_validate({"prompt": "A cat walks"})
    assert req.short_edge == 480
    assert req.duration_seconds == 5.0
    assert req.num_inference_steps is None
    assert req.flow_shift is None
    assert req.speed_lora is True
    assert req.aspect_ratio == "16:9"
    assert req.task == "t2va"


def test_invalid_steps_and_flow_shift():
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "num_inference_steps": 0})
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "flow_shift": 0})


def test_custom_short_edges_and_aspects():
    for edge in (360, 480, 720, 768):
        req = VideoRequest.model_validate({"prompt": "x", "short_edge": edge, "aspect_ratio": "9:16"})
        assert req.short_edge == edge
        assert req.aspect_ratio == "9:16"
    for bad in (64, 127, 2000):
        with pytest.raises(ValueError):
            VideoRequest.model_validate({"prompt": "x", "short_edge": bad})
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "aspect_ratio": "21:9"})


def test_auto_aspect_only_for_fl2va():
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "aspect_ratio": "auto"})
    req = VideoRequest.model_validate({
        "prompt": "x", "task": "fl2va", "aspect_ratio": "auto",
        "conditions": [{"type": "image", "uri": "file:///a.png", "role": "keyframe", "frame_index": 0}],
    })
    assert req.aspect_ratio == "auto"


def test_duration_range():
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "duration_seconds": 3.0})
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "duration_seconds": 16.0})


def test_fl2va_requires_keyframes():
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "task": "fl2va"})
    req = VideoRequest.model_validate({
        "prompt": "x", "task": "fl2va",
        "conditions": [{"type": "image", "uri": "file:///a.png", "role": "keyframe", "frame_index": 0}],
    })
    assert req.conditions[0].frame_index == 0


def test_ref2va_requires_reference():
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "task": "ref2va"})


def test_t2va_rejects_conditions():
    with pytest.raises(ValueError):
        VideoRequest.model_validate({"prompt": "x", "task": "t2va",
                                    "conditions": [{"type": "image", "uri": "file:///a.png"}]})
