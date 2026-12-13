"""Shared quaternion conversion and continuity utilities."""

from __future__ import annotations

import numpy as np


def align_quat_hemisphere(quats: np.ndarray) -> np.ndarray:
    """Flip quaternion signs along axis 0 so consecutive frames stay in one hemisphere."""
    out = np.asarray(quats, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[1] != 4:
        raise ValueError(f"quats must have shape (T, 4), got {out.shape}")
    for i in range(1, out.shape[0]):
        if float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] = -out[i]
    return out


def quat_xyzw_to_wxyz(quats: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from SciPy/GMR xyzw order to MuJoCo wxyz order."""
    arr = np.asarray(quats)
    return arr[..., [3, 0, 1, 2]]


def quat_wxyz_to_xyzw(quats: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from MuJoCo wxyz order to SciPy/GMR xyzw order."""
    arr = np.asarray(quats)
    return arr[..., [1, 2, 3, 0]]
