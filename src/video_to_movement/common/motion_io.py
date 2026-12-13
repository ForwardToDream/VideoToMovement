"""Serialization helpers for HumanMotionData (.npz + JSON metadata)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .schemas import HumanMotionData

_ARRAY_FIELDS = (
    "root_transl",
    "global_orient",
    "body_pose",
    "betas",
    "left_hand_pose",
    "right_hand_pose",
    "foot_contact",
    "keypoints_3d",
)


def validate_human_motion(motion: HumanMotionData) -> None:
    """Validate shapes, dtypes, and numerical finiteness of HumanMotionData."""
    if motion.fps <= 0:
        raise ValueError(f"fps must be > 0, got {motion.fps}")
    root = np.asarray(motion.root_transl)
    orient = np.asarray(motion.global_orient)
    body = np.asarray(motion.body_pose)

    if root.ndim != 2 or root.shape[1] != 3:
        raise ValueError(f"root_transl must have shape (T, 3), got {root.shape}")
    num_frames = root.shape[0]
    if num_frames == 0:
        raise ValueError("HumanMotionData cannot be empty (T=0)")
    if orient.ndim != 2 or orient.shape[0] != num_frames or orient.shape[1] not in (3, 4):
        raise ValueError(f"global_orient must have shape ({num_frames}, 3|4), got {orient.shape}")
    if body.ndim < 1 or body.shape[0] != num_frames:
        raise ValueError(f"body_pose must have leading dim {num_frames}, got {body.shape}")

    for name in ("root_transl", "global_orient", "body_pose"):
        arr = np.asarray(getattr(motion, name))
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {name}")

    if motion.foot_contact is not None:
        fc = np.asarray(motion.foot_contact)
        if fc.shape != (num_frames, 2):
            raise ValueError(f"foot_contact must have shape ({num_frames}, 2), got {fc.shape}")
        if not np.all(np.isfinite(fc)):
            raise ValueError("Non-finite values in foot_contact")

    if motion.keypoints_3d is not None:
        k3 = np.asarray(motion.keypoints_3d)
        if k3.ndim != 3 or k3.shape[0] != num_frames or k3.shape[2] != 3:
            raise ValueError(f"keypoints_3d must have shape ({num_frames}, K, 3), got {k3.shape}")
        if not np.all(np.isfinite(k3)):
            raise ValueError("Non-finite values in keypoints_3d")


def save_human_motion(motion: HumanMotionData, path: str | Path) -> Path:
    """Save HumanMotionData to a compressed .npz archive."""
    validate_human_motion(motion)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "fps": np.array(float(motion.fps), dtype=np.float64),
        "model_type": np.array(str(motion.model_type)),
        "metadata_json": np.array(json.dumps(motion.metadata, ensure_ascii=False)),
    }
    for name in _ARRAY_FIELDS:
        val = getattr(motion, name)
        if val is not None:
            payload[name] = np.asarray(val, dtype=np.float32)

    np.savez_compressed(out_path, **payload)
    return out_path


def load_human_motion(path: str | Path) -> HumanMotionData:
    """Load HumanMotionData from a .npz archive saved by save_human_motion."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"HumanMotionData file not found: {in_path}")

    with np.load(in_path, allow_pickle=False) as data:
        fps = float(data["fps"].item())
        model_type = str(data["model_type"].item())
        metadata = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}

        kwargs: Dict[str, Any] = {
            "fps": fps,
            "model_type": model_type,
            "metadata": metadata,
        }
        for name in _ARRAY_FIELDS:
            kwargs[name] = np.array(data[name], dtype=np.float32) if name in data else None

    motion = HumanMotionData(**kwargs)
    validate_human_motion(motion)
    return motion
