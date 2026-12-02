"""Read-only adapter for loading GVHMR hmr4d_results.pt into HumanMotionData."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from video_to_movement.common.schemas import HumanMotionData

Y_UP_TO_Z_UP = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32
)


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _rotate_axis_angle_y_to_z(axis_angles: np.ndarray) -> np.ndarray:
    """Left-multiply orientation vectors by Y_UP_TO_Z_UP via scipy Rotation."""
    from scipy.spatial.transform import Rotation as R

    r_align = R.from_matrix(Y_UP_TO_Z_UP)
    r_orig = R.from_rotvec(axis_angles)
    return (r_align * r_orig).as_rotvec().astype(np.float32)


def gvhmr_dict_to_human_motion(
    pred: Mapping[str, Any],
    fps: float = 30.0,
    source_video: str = "",
) -> HumanMotionData:
    """Convert an in-memory GVHMR prediction dictionary to Z-up HumanMotionData."""
    smpl_global = pred["smpl_params_global"]
    body_pose = _to_numpy(smpl_global["body_pose"]).astype(np.float32)
    global_orient_y = _to_numpy(smpl_global["global_orient"]).astype(np.float32)
    transl_y = _to_numpy(smpl_global["transl"]).astype(np.float32)
    betas_raw = _to_numpy(smpl_global["betas"]).astype(np.float32)

    betas_1d = betas_raw[0] if betas_raw.ndim > 1 else betas_raw
    if betas_1d.shape[0] < 16:
        betas_1d = np.pad(betas_1d, (0, 16 - betas_1d.shape[0]))

    root_transl = (transl_y @ Y_UP_TO_Z_UP.T).astype(np.float32)
    global_orient = _rotate_axis_angle_y_to_z(global_orient_y)

    metadata: dict[str, Any] = {
        "backend": "gvhmr",
        "coord_frame": "z_up",
        "source_video": source_video,
    }
    if "static_conf_logits" in pred:
        metadata["static_conf_logits_shape"] = list(
            _to_numpy(pred["static_conf_logits"]).shape
        )

    return HumanMotionData(
        fps=float(fps),
        model_type="smplx",
        root_transl=root_transl,
        global_orient=global_orient,
        body_pose=body_pose,
        betas=betas_1d.astype(np.float32),
        metadata=metadata,
    )


def load_gvhmr_results(
    pt_path: str | Path,
    fps: float = 30.0,
    source_video: str = "",
) -> HumanMotionData:
    """Load a GVHMR hmr4d_results.pt checkpoint file into Z-up HumanMotionData."""
    import torch

    path = Path(pt_path)
    if not path.is_file():
        raise FileNotFoundError(f"GVHMR prediction file not found: {path}")
    pred = torch.load(path, map_location="cpu")
    return gvhmr_dict_to_human_motion(pred, fps=fps, source_video=source_video)
