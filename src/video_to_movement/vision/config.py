"""Configuration dataclasses and YAML loader for the vision stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class SAM3DBodyConfig:
    """Configuration for the SAM3DBody-cpp offline C++ backend."""

    binary_path: str = "data/checkpoints/sam3dbody_build/offline_sam_3dbody_render"
    onnx_dir: str = "data/checkpoints/sam3dbody"
    backbone_name: str = "backbone_fp16_trt.onnx"
    bvh_template: str = "reference/third_party/vision/SAM3DBody-cpp/bvh/lafan.bvh"
    ort_lib_dir: str = "data/checkpoints/onnxruntime-gpu-1.32.0/lib"
    cuda_device: int = 0
    refined_pose: bool = True
    smoothing: str = "zero-phase"
    bw_cutoff: float = 6.0
    interpolate_jitter: bool = True
    foot_contact: bool = True
    static_scene: bool = True
    max_persons: int = 1


@dataclass
class RTMW3DConfig:
    """Configuration for the OpenMMLab rtmlib Wholebody3d (RTMW3D) backend."""

    backend: str = "onnxruntime"
    device: str = "auto"  # "auto", "cuda", or "cpu"
    mode: str = "balanced"  # rtmlib Wholebody3d only defines "balanced" (RTMW3D-x)
    det_frequency: int = 5
    tracking: bool = False
    min_keypoint_confidence: float = 0.25


@dataclass
class FootContactConfig:
    """Thresholds for kinematic foot-ground contact detection."""

    method: str = "hybrid_kinematic"
    left_foot_joints: List[str] = field(
        default_factory=lambda: ["left_ankle", "left_foot"]
    )
    right_foot_joints: List[str] = field(
        default_factory=lambda: ["right_ankle", "right_foot"]
    )
    velocity_threshold_m_s: float = 0.12
    height_threshold_m: float = 0.06
    min_stance_frames: int = 3
    hysteresis_margin: float = 0.02


@dataclass
class PostprocessConfig:
    """Post-processing options for stationary-camera in-place dance."""

    center_initial_xy: bool = True
    align_ground_z: bool = True
    detrend_xy_drift: bool = False
    max_expected_xy_radius_m: float = 1.0
    pre_filter_enabled: bool = False
    pre_filter_method: str = "one_euro"
    pre_filter_min_cutoff_hz: float = 1.5
    pre_filter_beta: float = 0.05


@dataclass
class VisionConfig:
    """Top-level configuration parsed from config/robots/*/vision.yaml."""

    primary_backend: str = "sam3dbody"
    secondary_backend: str = "rtmw3d"
    device: str = "auto"
    target_fps: float = 30.0
    static_cam: bool = True
    sam3dbody: SAM3DBodyConfig = field(default_factory=SAM3DBodyConfig)
    rtmw3d: RTMW3DConfig = field(default_factory=RTMW3DConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    foot_contact: FootContactConfig = field(default_factory=FootContactConfig)
    raw: Dict[str, Any] = field(default_factory=dict)


def load_vision_config(path: str | Path) -> VisionConfig:
    """Load VisionConfig from a YAML file."""
    cfg_path = Path(path)
    payload = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    v = payload.get("vision", payload)

    sam_raw = v.get("sam3dbody", {}) or {}
    rtmw_raw = v.get("rtmw3d", {}) or {}
    cam_raw = v.get("camera_and_global_motion", {}) or {}
    coord_raw = v.get("coordinate_alignment", {}) or {}
    inplace_raw = v.get("inplace_dance_postprocess", {}) or {}
    filter_raw = inplace_raw.get("pre_filter", {}) or {}
    fc_raw = v.get("foot_contact_estimation", {}) or {}

    return VisionConfig(
        primary_backend=str(v.get("primary_backend", "sam3dbody")),
        secondary_backend=str(v.get("secondary_backend", "rtmw3d")),
        device=str(v.get("device", "auto")),
        target_fps=float(v.get("target_fps", 30.0)),
        static_cam=bool(cam_raw.get("static_cam", True)),
        sam3dbody=SAM3DBodyConfig(
            binary_path=str(
                sam_raw.get(
                    "binary_path",
                    "data/checkpoints/sam3dbody_build/offline_sam_3dbody_render",
                )
            ),
            onnx_dir=str(sam_raw.get("onnx_dir", "data/checkpoints/sam3dbody")),
            backbone_name=str(sam_raw.get("backbone_name", "backbone_fp16_trt.onnx")),
            bvh_template=str(
                sam_raw.get(
                    "bvh_template",
                    "reference/third_party/vision/SAM3DBody-cpp/bvh/lafan.bvh",
                )
            ),
            ort_lib_dir=str(
                sam_raw.get("ort_lib_dir", "data/checkpoints/onnxruntime-gpu-1.32.0/lib")
            ),
            cuda_device=int(sam_raw.get("cuda_device", 0)),
            refined_pose=bool(sam_raw.get("refined_pose", True)),
            smoothing=str(sam_raw.get("smoothing", "zero-phase")),
            bw_cutoff=float(sam_raw.get("bw_cutoff", 6.0)),
            interpolate_jitter=bool(sam_raw.get("interpolate_jitter", True)),
            foot_contact=bool(sam_raw.get("foot_contact", True)),
            static_scene=bool(sam_raw.get("static_scene", cam_raw.get("static_cam", True))),
            max_persons=int(sam_raw.get("max_persons", 1)),
        ),
        rtmw3d=RTMW3DConfig(
            backend=str(rtmw_raw.get("backend", "onnxruntime")),
            device=str(rtmw_raw.get("device", v.get("device", "auto"))),
            mode=str(rtmw_raw.get("mode", "balanced")),
            det_frequency=int(rtmw_raw.get("det_frequency", 5)),
            tracking=bool(rtmw_raw.get("tracking", False)),
            min_keypoint_confidence=float(
                rtmw_raw.get("min_keypoint_confidence", 0.25)
            ),
        ),
        postprocess=PostprocessConfig(
            center_initial_xy=bool(coord_raw.get("center_initial_xy", True)),
            align_ground_z=bool(coord_raw.get("align_ground_z", True)),
            detrend_xy_drift=bool(inplace_raw.get("detrend_xy_drift", False)),
            max_expected_xy_radius_m=float(
                inplace_raw.get("max_expected_xy_radius_m", 1.0)
            ),
            pre_filter_enabled=bool(filter_raw.get("enabled", False)),
            pre_filter_method=str(filter_raw.get("method", "one_euro")),
            pre_filter_min_cutoff_hz=float(
                filter_raw.get("min_cutoff_hz", 1.5)
            ),
            pre_filter_beta=float(filter_raw.get("beta", 0.05)),
        ),
        foot_contact=FootContactConfig(
            method=str(fc_raw.get("method", "hybrid_kinematic")),
            left_foot_joints=list(
                fc_raw.get("left_foot_joints", ["left_ankle", "left_foot"])
            ),
            right_foot_joints=list(
                fc_raw.get("right_foot_joints", ["right_ankle", "right_foot"])
            ),
            velocity_threshold_m_s=float(
                fc_raw.get("velocity_threshold_m_s", 0.12)
            ),
            height_threshold_m=float(fc_raw.get("height_threshold_m", 0.06)),
            min_stance_frames=int(fc_raw.get("min_stance_frames", 3)),
            hysteresis_margin=float(fc_raw.get("hysteresis_margin", 0.02)),
        ),
        raw=v,
    )
