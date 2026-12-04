"""Vision stage: monocular 2D/3D pose extraction, coordinate alignment, and foot contacts."""

from .config import SAM3DBODY_BACKEND, VisionConfig, load_vision_config
from .io import load_human_motion, save_human_motion, validate_human_motion
from .postprocess import estimate_smpl24_foot_contact, stabilize_smpl24_zup
from .preprocess import VideoMeta, probe_video, resample_video_to_fps
from .runner import extract_human_motion, extract_vision_batch
from .skeleton import (
    SMPL_24_JOINT_NAMES,
    compute_smpl24_orientations,
    export_lafan1_bvh,
)
from .store import (
    DEFAULT_RAW_VIDEOS_DIR,
    DEFAULT_VISION_STORE,
    discover_videos,
    discover_vision_motions,
    load_cached_vision_motion,
    read_vision_meta,
    resolve_source_video_for_motion,
    save_vision_cache_entry,
    vision_entry_dir,
)

__all__ = [
    "DEFAULT_RAW_VIDEOS_DIR",
    "DEFAULT_VISION_STORE",
    "SMPL_24_JOINT_NAMES",
    "SAM3DBODY_BACKEND",
    "VideoMeta",
    "VisionConfig",
    "compute_smpl24_orientations",
    "discover_videos",
    "discover_vision_motions",
    "estimate_smpl24_foot_contact",
    "export_lafan1_bvh",
    "extract_human_motion",
    "extract_vision_batch",
    "load_cached_vision_motion",
    "load_human_motion",
    "load_vision_config",
    "probe_video",
    "read_vision_meta",
    "resample_video_to_fps",
    "resolve_source_video_for_motion",
    "save_human_motion",
    "save_vision_cache_entry",
    "stabilize_smpl24_zup",
    "validate_human_motion",
    "vision_entry_dir",
]
