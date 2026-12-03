"""Vision stage: monocular 2D/3D pose extraction, coordinate alignment, and foot contacts."""

from .config import SAM3DBODY_BACKEND, VisionConfig, load_vision_config
from .io import load_human_motion, save_human_motion, validate_human_motion
from .postprocess import estimate_smpl24_foot_contact, stabilize_smpl24_zup
from .preprocess import VideoMeta, probe_video, resample_video_to_fps
from .runner import extract_human_motion
from .skeleton import (
    SMPL_24_JOINT_NAMES,
    compute_smpl24_orientations,
    export_lafan1_bvh,
)

__all__ = [
    "SMPL_24_JOINT_NAMES",
    "SAM3DBODY_BACKEND",
    "VideoMeta",
    "VisionConfig",
    "compute_smpl24_orientations",
    "estimate_smpl24_foot_contact",
    "export_lafan1_bvh",
    "extract_human_motion",
    "load_human_motion",
    "load_vision_config",
    "probe_video",
    "resample_video_to_fps",
    "save_human_motion",
    "stabilize_smpl24_zup",
    "validate_human_motion",
]
