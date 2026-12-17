"""Vision subsystem boundary (YuNet + YuNet-crop MediaPipe + SFace)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VisionPipelineConfig:
    idle_fps: float = 1.5
    active_fps: float = 5.0
    yunet_score_threshold: float = 0.6
    mediapipe_crop_margin: float = 0.45
    mediapipe_min_crop_px: int = 256
    anti_spoofing_supported: bool = False
