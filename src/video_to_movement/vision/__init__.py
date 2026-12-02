"""Vision stage: monocular 2D/3D pose extraction, coordinate alignment, and foot contacts."""

from .config import VisionConfig, load_vision_config
from .io import load_human_motion, save_human_motion, validate_human_motion
from .postprocess import align_inplace_ground_and_root, estimate_foot_contact
from .preprocess import VideoMeta, probe_video, resample_video_to_fps
from .runner import extract_human_motion
from .skeleton import (
    SMPL_24_JOINT_NAMES,
    coco133_to_smpl24,
    compute_smpl24_orientations,
    export_lafan1_bvh,
    unproject_rtmw3d_to_zup,
)

__all__ = [
    "SMPL_24_JOINT_NAMES",
    "VideoMeta",
    "VisionConfig",
    "align_inplace_ground_and_root",
    "coco133_to_smpl24",
    "compute_smpl24_orientations",
    "estimate_foot_contact",
    "export_lafan1_bvh",
    "extract_human_motion",
    "load_human_motion",
    "load_vision_config",
    "probe_video",
    "resample_video_to_fps",
    "save_human_motion",
    "unproject_rtmw3d_to_zup",
    "validate_human_motion",
]
