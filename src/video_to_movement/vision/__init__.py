"""Vision stage: monocular 2D/3D pose extraction, coordinate alignment, and foot contacts."""

from .config import (
    SAM3DBODY_BACKEND,
    VISION_POSTPROCESS_VERSION,
    VisionConfig,
    load_vision_config,
    vision_inference_fingerprint,
    vision_inference_params,
    vision_postprocess_fingerprint,
)
from .io import load_human_motion, save_human_motion, validate_human_motion
from .postprocess import estimate_smpl24_foot_contact, stabilize_smpl24_zup
from .preprocess import VideoMeta, probe_video, resample_video_to_fps
from .runner import (
    extract_human_motion,
    extract_vision_batch,
    postprocess_lafan_bvh,
    repostprocess_cached_bvh,
)
from .skeleton import (
    SMPL_24_JOINT_NAMES,
    compute_smpl24_orientations,
)
from .store import (
    DEFAULT_RAW_VIDEOS_DIR,
    DEFAULT_VISION_STORE,
    discover_videos,
    discover_vision_motions,
    is_postprocess_current,
    load_cached_vision_bvh,
    load_cached_vision_motion,
    read_vision_meta,
    resolve_source_video_for_motion,
    save_vision_cache_entry,
    vision_entry_dir,
)

__all__ = [
    "DEFAULT_RAW_VIDEOS_DIR",
    "DEFAULT_VISION_STORE",
    "SAM3DBODY_BACKEND",
    "SMPL_24_JOINT_NAMES",
    "VISION_POSTPROCESS_VERSION",
    "VideoMeta",
    "VisionConfig",
    "compute_smpl24_orientations",
    "discover_videos",
    "discover_vision_motions",
    "estimate_smpl24_foot_contact",
    "extract_human_motion",
    "extract_vision_batch",
    "is_postprocess_current",
    "load_cached_vision_bvh",
    "load_cached_vision_motion",
    "load_human_motion",
    "load_vision_config",
    "postprocess_lafan_bvh",
    "probe_video",
    "read_vision_meta",
    "repostprocess_cached_bvh",
    "resample_video_to_fps",
    "resolve_source_video_for_motion",
    "save_human_motion",
    "save_vision_cache_entry",
    "stabilize_smpl24_zup",
    "validate_human_motion",
    "vision_entry_dir",
    "vision_inference_fingerprint",
    "vision_inference_params",
    "vision_postprocess_fingerprint",
]
