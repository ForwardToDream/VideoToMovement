"""Configuration dataclasses and YAML loader for the vision stage."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

SAM3DBODY_BACKEND = "sam3dbody"
SAM3DBODY_INPUT_PADDING = "black_square"
VISION_POSTPROCESS_VERSION = 2
DEFAULT_SAM_BINARY = "runtime/sam3dbody/build/offline_sam_3dbody_render"
DEFAULT_SAM_ORT_LIB = "runtime/sam3dbody/onnxruntime-gpu-1.32.0/lib"


@dataclass
class SAM3DBodyConfig:
    """Configuration for the SAM3DBody-cpp offline C++ backend."""

    binary_path: str = DEFAULT_SAM_BINARY
    onnx_dir: str = "data/checkpoints/sam3dbody"
    backbone_name: str = "backbone_fp16_trt.onnx"
    bvh_template: str = "reference/third_party/vision/SAM3DBody-cpp/bvh/lafan.bvh"
    ort_lib_dir: str = DEFAULT_SAM_ORT_LIB
    cuda_device: int = 0
    refined_pose: bool = True
    smoothing: str = "zero-phase"
    bw_cutoff: float = 6.0
    interpolate_jitter: bool = True
    foot_contact: bool = True
    static_scene: bool = True
    max_persons: int = 1


@dataclass
class FootContactConfig:
    """Thresholds for kinematic foot-ground contact detection."""

    velocity_threshold_m_s: float = 0.12
    height_threshold_m: float = 0.06
    min_stance_frames: int = 3
    hysteresis_margin: float = 0.02


@dataclass
class PostprocessConfig:
    """Post-processing options for stationary-camera in-place dance."""

    center_initial_xy: bool = True
    align_ground_z: bool = True
    stabilize_enabled: bool = True
    depth_cutoff_hz: float = 1.8
    lateral_cutoff_hz: float = 3.5
    local_pose_cutoff_hz: float = 4.5
    contact_anchor_strength: float = 0.85


@dataclass
class VisionConfig:
    """Top-level configuration parsed from config/robots/*/vision.yaml."""

    target_fps: float = 30.0
    sam3dbody: SAM3DBodyConfig = field(default_factory=SAM3DBodyConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    foot_contact: FootContactConfig = field(default_factory=FootContactConfig)


def file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 of a file using streaming 1 MiB reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=256)
def _asset_hash(path: Path, identity: tuple[int, ...]) -> str:
    # Reuse large weight digests across a batch only while file identity is unchanged.
    return file_sha256(path)


def _inference_assets_hash(sam: SAM3DBodyConfig) -> str:
    root = Path(sam.onnx_dir)
    assets = {
        f"models/{p.name}": p for p in root.glob("*")
        if p.suffix in {".onnx", ".data", ".gguf", ".bin", ".lbs"}
        and not p.name.startswith("backbone")
    }
    assets["backbone"] = root / sam.backbone_name
    assets["backbone_data"] = root / (sam.backbone_name + ".data")
    assets["binary"] = Path(sam.binary_path)
    assets["template"] = Path(sam.bvh_template)
    hashes = {}
    for name, path in assets.items():
        if path.is_file():
            st = path.stat()
            identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            hashes[name] = _asset_hash(path.resolve(), identity)
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def vision_inference_params(cfg: VisionConfig | None = None) -> dict[str, object]:
    """Return canonical Layer-1 inference settings that determine raw SAM3DBody BVH output."""
    resolved = cfg if cfg is not None else VisionConfig()
    sam = resolved.sam3dbody
    return {
        "inference_padding": SAM3DBODY_INPUT_PADDING,
        "target_fps": float(resolved.target_fps),
        "backbone_name": str(sam.backbone_name),
        "assets_sha256": _inference_assets_hash(sam),
        "refined_pose": bool(sam.refined_pose),
        "smoothing": str(sam.smoothing),
        "bw_cutoff": float(sam.bw_cutoff),
        "interpolate_jitter": bool(sam.interpolate_jitter),
        "foot_contact": bool(sam.foot_contact),
        "static_scene": bool(sam.static_scene),
        "max_persons": int(sam.max_persons),
    }


def inference_params_fingerprint(params: dict[str, object]) -> str:
    raw = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def vision_inference_fingerprint(cfg: VisionConfig | None = None) -> str:
    """Deterministic digest of Layer-1 inference settings affecting raw BVH generation."""
    return inference_params_fingerprint(vision_inference_params(cfg))


def vision_postprocess_fingerprint(cfg: VisionConfig | None = None) -> str:
    """Deterministic digest of the postprocess algorithm version and active config parameters."""
    resolved = cfg if cfg is not None else VisionConfig()
    payload = {
        "version": VISION_POSTPROCESS_VERSION,
        "postprocess": asdict(resolved.postprocess),
        "foot_contact": asdict(resolved.foot_contact),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_vision_config(path: str | Path) -> VisionConfig:
    """Load VisionConfig from a YAML file."""
    cfg_path = Path(path)
    payload = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    v = payload.get("vision", payload)

    backend = v.get("primary_backend", SAM3DBODY_BACKEND)
    if backend != SAM3DBODY_BACKEND:
        raise ValueError(f"Unsupported vision backend {backend!r}; use SAM3DBody-cpp (sam3dbody).")

    sam_raw = v.get("sam3dbody", {}) or {}
    coord_raw = v.get("coordinate_alignment", {}) or {}
    fc_raw = v.get("foot_contact_estimation", {}) or {}

    return VisionConfig(
        target_fps=float(v.get("target_fps", 30.0)),
        sam3dbody=SAM3DBodyConfig(
            binary_path=str(sam_raw.get("binary_path", DEFAULT_SAM_BINARY)),
            onnx_dir=str(sam_raw.get("onnx_dir", "data/checkpoints/sam3dbody")),
            backbone_name=str(sam_raw.get("backbone_name", "backbone_fp16_trt.onnx")),
            bvh_template=str(
                sam_raw.get(
                    "bvh_template",
                    "reference/third_party/vision/SAM3DBody-cpp/bvh/lafan.bvh",
                )
            ),
            ort_lib_dir=str(sam_raw.get("ort_lib_dir", DEFAULT_SAM_ORT_LIB)),
            cuda_device=int(sam_raw.get("cuda_device", 0)),
            refined_pose=bool(sam_raw.get("refined_pose", True)),
            smoothing=str(sam_raw.get("smoothing", "zero-phase")),
            bw_cutoff=float(sam_raw.get("bw_cutoff", 6.0)),
            interpolate_jitter=bool(sam_raw.get("interpolate_jitter", True)),
            foot_contact=bool(sam_raw.get("foot_contact", True)),
            static_scene=bool(sam_raw.get("static_scene", True)),
            max_persons=int(sam_raw.get("max_persons", 1)),
        ),
        postprocess=PostprocessConfig(
            center_initial_xy=bool(coord_raw.get("center_initial_xy", True)),
            align_ground_z=bool(coord_raw.get("align_ground_z", True)),
            stabilize_enabled=bool(coord_raw.get("stabilize_enabled", True)),
            depth_cutoff_hz=float(coord_raw.get("depth_cutoff_hz", 1.8)),
            lateral_cutoff_hz=float(coord_raw.get("lateral_cutoff_hz", 3.5)),
            local_pose_cutoff_hz=float(coord_raw.get("local_pose_cutoff_hz", 4.5)),
            contact_anchor_strength=float(coord_raw.get("contact_anchor_strength", 0.85)),
        ),
        foot_contact=FootContactConfig(
            velocity_threshold_m_s=float(
                fc_raw.get("velocity_threshold_m_s", 0.12)
            ),
            height_threshold_m=float(fc_raw.get("height_threshold_m", 0.06)),
            min_stance_frames=int(fc_raw.get("min_stance_frames", 3)),
            hysteresis_margin=float(fc_raw.get("hysteresis_margin", 0.02)),
        ),
    )
