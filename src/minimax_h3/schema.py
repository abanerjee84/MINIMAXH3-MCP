from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

TASKS = {"t2va", "fl2va", "ref2va"}
ASPECT_RATIOS = {"16:9", "9:16", "1:1", "4:3", "3:4", "auto"}
SHORT_EDGE_MIN = 128
SHORT_EDGE_MAX = 1080


class Condition(BaseModel):
    type: str  # image | video | video_audio
    uri: str  # file:// absolute path (server-local)
    role: str = "reference"
    frame_index: int | None = None  # fl2va keyframes: 0 (first) or -1 (last)
    start_time_seconds: float = 0.0


class VideoRequest(BaseModel):
    prompt: str
    task: str = "t2va"
    short_edge: int = 480
    aspect_ratio: str = "16:9"
    duration_seconds: float = 5.0
    # None = auto: 4 steps when the LightX2V Turbo LoRA is used, 20 with the base model.
    num_inference_steps: int | None = None
    # None = auto: 6.0 with the 4-step Turbo LoRA, 12.0 with the base model.
    flow_shift: float | None = None
    audio_flow_shift: float = 3.0
    # Use the LightX2V MiniMax-H3 Turbo LoRA (4-step, shift 6) when its file is present.
    speed_lora: bool = True
    seed: int | None = None
    conditions: list[Condition] = Field(default_factory=list)
    client_request_id: str | None = None

    @model_validator(mode="after")
    def _validate(self):
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}")
        if not 4.0 <= self.duration_seconds <= 15.0:
            raise ValueError("duration_seconds must be between 4 and 15 (H3 release range)")
        if not SHORT_EDGE_MIN <= self.short_edge <= SHORT_EDGE_MAX:
            raise ValueError(f"short_edge must be between {SHORT_EDGE_MIN} and {SHORT_EDGE_MAX} "
                             "(e.g. 360, 480, 720, 768; dimensions snap up to multiples of 32)")
        if self.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect_ratio must be one of {sorted(ASPECT_RATIOS)}")
        if self.aspect_ratio == "auto" and self.task != "fl2va":
            raise ValueError("aspect_ratio 'auto' is only valid for fl2va (uses the first frame's size)")
        if self.num_inference_steps is not None and self.num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive")
        if self.flow_shift is not None and self.flow_shift <= 0:
            raise ValueError("flow_shift must be positive")
        if self.task == "fl2va":
            if not 1 <= len(self.conditions) <= 2:
                raise ValueError("fl2va requires one or two image keyframe conditions")
            for cond in self.conditions:
                if cond.type != "image" or cond.role != "keyframe" or cond.frame_index not in {0, -1}:
                    raise ValueError("fl2va conditions must be image keyframes with frame_index 0 or -1")
        if self.task == "ref2va" and not self.conditions:
            raise ValueError("ref2va requires at least one reference condition")
        if self.task == "t2va" and self.conditions:
            raise ValueError("t2va takes no conditions")
        return self

