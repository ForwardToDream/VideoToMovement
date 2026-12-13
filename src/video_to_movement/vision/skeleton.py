"""SMPL-24 joint topology and analytical bone-orientation synthesis."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

# Canonical 24 SMPL joint names (matches leju-gmr SMPL_JOINT_NAMES)
SMPL_24_JOINT_NAMES: Tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
)

SMPL_24_PARENTS: Tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21
)


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(norm > 1e-6, v / np.maximum(norm, 1e-6), fallback)


def _orthonormal_frame(primary: np.ndarray, secondary: np.ndarray, axis_order: str = "z_up_x_fwd") -> np.ndarray:
    """Build right-handed (T, 3, 3) rotation matrices from two guide vectors."""
    t_len = primary.shape[0]
    fb_x = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (t_len, 3))
    fb_y = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (t_len, 3))
    fb_z = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (t_len, 3))

    if axis_order == "z_up_y_left":
        z = _normalize(primary, fb_z)
        x = _normalize(np.cross(secondary, z), fb_x)
        y = _normalize(np.cross(z, x), fb_y)
    elif axis_order == "y_left_x_fwd":
        y = _normalize(primary, fb_y)
        z = _normalize(np.cross(secondary, y), fb_z)
        x = _normalize(np.cross(y, z), fb_x)
    elif axis_order == "y_right_x_fwd":
        y = _normalize(-primary, -fb_y)
        z = _normalize(np.cross(secondary, y), fb_z)
        x = _normalize(np.cross(y, z), fb_x)
    elif axis_order == "x_fwd_z_up":
        x = _normalize(primary, fb_x)
        y = _normalize(np.cross(secondary, x), fb_y)
        z = _normalize(np.cross(x, y), fb_z)
    else:  # z along primary (+Z), x from secondary (+X forward)
        z = _normalize(primary, fb_z)
        y = _normalize(np.cross(z, secondary), fb_y)
        x = _normalize(np.cross(y, z), fb_x)

    return np.stack([x, y, z], axis=-1)


def compute_smpl24_orientations(
    smpl24: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute global_orient (T, 3) and body_pose (T, 63) axis-angles from SMPL-24 joints."""
    t_len = smpl24.shape[0]
    frames = np.broadcast_to(np.eye(3, dtype=np.float64)[None, None, ...], (t_len, 24, 3, 3)).copy()

    pelvis_up = smpl24[:, 9] - smpl24[:, 0]
    hip_left = smpl24[:, 1] - smpl24[:, 2]
    sh_left = smpl24[:, 16] - smpl24[:, 17]

    frames[:, 0] = _orthonormal_frame(pelvis_up, hip_left, axis_order="z_up_y_left")
    torso_frame = _orthonormal_frame(smpl24[:, 12] - smpl24[:, 3], sh_left, axis_order="z_up_y_left")
    for j in (3, 6, 9, 12, 15, 13, 14):
        frames[:, j] = torso_frame

    pelvis_fwd = frames[:, 0, :, 0]
    torso_fwd = torso_frame[:, :, 0]

    # Legs: thighs & shins align +Z distal->proximal (upward) with pelvis_fwd;
    # feet align +X along ankle->toe with shin upward as secondary so ankle pitch & yaw are preserved.
    frames[:, 1] = _orthonormal_frame(smpl24[:, 1] - smpl24[:, 4], pelvis_fwd, axis_order="z_up_x_fwd")
    frames[:, 4] = _orthonormal_frame(smpl24[:, 4] - smpl24[:, 7], pelvis_fwd, axis_order="z_up_x_fwd")
    frames[:, 7] = _orthonormal_frame(smpl24[:, 10] - smpl24[:, 7], smpl24[:, 4] - smpl24[:, 7], axis_order="x_fwd_z_up")
    frames[:, 10] = frames[:, 7]

    frames[:, 2] = _orthonormal_frame(smpl24[:, 2] - smpl24[:, 5], pelvis_fwd, axis_order="z_up_x_fwd")
    frames[:, 5] = _orthonormal_frame(smpl24[:, 5] - smpl24[:, 8], pelvis_fwd, axis_order="z_up_x_fwd")
    frames[:, 8] = _orthonormal_frame(smpl24[:, 11] - smpl24[:, 8], smpl24[:, 5] - smpl24[:, 8], axis_order="x_fwd_z_up")
    frames[:, 11] = frames[:, 8]

    # Arms
    frames[:, 16] = _orthonormal_frame(smpl24[:, 18] - smpl24[:, 16], torso_fwd, axis_order="y_left_x_fwd")
    frames[:, 18] = _orthonormal_frame(smpl24[:, 20] - smpl24[:, 18], torso_fwd, axis_order="y_left_x_fwd")
    frames[:, 20] = _orthonormal_frame(smpl24[:, 22] - smpl24[:, 20], torso_fwd, axis_order="y_left_x_fwd")

    frames[:, 17] = _orthonormal_frame(smpl24[:, 19] - smpl24[:, 17], torso_fwd, axis_order="y_right_x_fwd")
    frames[:, 19] = _orthonormal_frame(smpl24[:, 21] - smpl24[:, 19], torso_fwd, axis_order="y_right_x_fwd")
    frames[:, 21] = _orthonormal_frame(smpl24[:, 23] - smpl24[:, 21], torso_fwd, axis_order="y_right_x_fwd")

    global_orient = R.from_matrix(frames[:, 0]).as_rotvec().astype(np.float32)

    local_rotvecs = np.zeros((t_len, 21, 3), dtype=np.float32)
    for j in range(1, 22):
        parent = SMPL_24_PARENTS[j]
        r_rel = np.einsum("tji,tjk->tik", frames[:, parent], frames[:, j])
        local_rotvecs[:, j - 1] = R.from_matrix(r_rel).as_rotvec().astype(np.float32)

    return global_orient, local_rotvecs.reshape(t_len, 63)
