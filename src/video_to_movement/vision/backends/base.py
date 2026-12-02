"""Shared backend interface and raw prediction containers for vision extractors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

import numpy as np


@dataclass
class RawVisionPrediction:
    """Raw 2D/3D keypoint sequence produced by a pose/mocap backend."""

    fps: float
    keypoints_2d: np.ndarray  # (T, K, 2) pixel coordinates
    keypoints_3d: np.ndarray  # (T, K, 3) raw 3D coordinates in backend convention
    scores: np.ndarray  # (T, K) per-keypoint confidence [0, 1]
    keypoint_format: str  # e.g., "coco_wholebody_133"
    image_size_wh: tuple[int, int]  # (width, height)
    source_video: str
    bboxes_xyxy: Optional[np.ndarray] = None  # (T, 4) detected person bbox
    metadata: Dict[str, Any] = field(default_factory=dict)


class VisionBackend(Protocol):
    """Protocol implemented by all video-to-pose extraction backends."""

    name: str

    def extract(self, video_path: Path, fps: float) -> RawVisionPrediction:
        """Extract raw 2D/3D pose predictions from a resampled video."""
        ...
