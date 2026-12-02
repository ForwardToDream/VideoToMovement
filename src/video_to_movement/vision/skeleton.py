"""Coordinate unprojection, SMPL-24 synthesis, bone orientations, and BVH export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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

# COCO-WholeBody-133 landmark indices used for body + feet + hands
_NOSE = 0
_L_EAR = 3
_R_EAR = 4
_L_SHOULDER = 5
_R_SHOULDER = 6
_L_ELBOW = 7
_R_ELBOW = 8
_L_WRIST = 9
_R_WRIST = 10
_L_HIP = 11
_R_HIP = 12
_L_KNEE = 13
_R_KNEE = 14
_L_ANKLE = 15
_R_ANKLE = 16
_L_BIG_TOE = 17
_L_SMALL_TOE = 18
_L_HEEL = 19
_R_BIG_TOE = 20
_R_SMALL_TOE = 21
_R_HEEL = 22
_L_HAND_MCP = 100
_R_HAND_MCP = 121


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-6, v / np.maximum(norm, 1e-6), fallback)
    return safe


def _orthonormal_frame(primary: np.ndarray, secondary: np.ndarray, axis_order: str = "zyx") -> np.ndarray:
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
    else:  # default: z along bone, x from secondary
        z = _normalize(primary, fb_z)
        y = _normalize(np.cross(z, secondary), fb_y)
        x = _normalize(np.cross(y, z), fb_x)

    return np.stack([x, y, z], axis=-1)


def _enforce_rotvec_continuity(rotvecs: np.ndarray) -> np.ndarray:
    """Ensure consecutive axis-angle vectors stay on the continuous quaternion hemisphere."""
    quats = R.from_rotvec(rotvecs).as_quat()  # (T, 4)
    for t in range(1, quats.shape[0]):
        if np.dot(quats[t], quats[t - 1]) < 0.0:
            quats[t] = -quats[t]
    return R.from_quat(quats).as_rotvec().astype(np.float32)


def unproject_rtmw3d_to_zup(
    keypoints_2d: np.ndarray,
    raw_z_rel_m: np.ndarray,
    image_size_wh: tuple[int, int],
    scores: np.ndarray | None = None,
    nominal_nose_to_ankle_m: float = 1.48,
) -> np.ndarray:
    """Reconstruct canonical Z-up metric 3D keypoints (T, K, 3) from RTMW3D outputs.

    Empirically verified RTMW3D convention:
    - keypoints_2d[..., 0] (u): rightward in image -> +Y in Z-up (dancer's left)
    - keypoints_2d[..., 1] (v): downward in image -> -Z in Z-up (up = -v)
    - raw_z_rel_m: camera-Z offset relative to root in meters (negative = closer to camera)
      -> +X (dancer forward toward camera) = -raw_z_rel_m

    Returns (T, K, 3) in right-handed canonical Z-up coordinates [meters].
    """
    w, h = image_size_wh
    cx, cy = 0.5 * w, 0.5 * h
    fx = fy = float(max(w, h)) * 0.9

    u = keypoints_2d[..., 0]
    v = keypoints_2d[..., 1]

    # Estimate metric scale from median nose-to-mid-ankle pixel span
    ankle_v = 0.5 * (v[:, _L_ANKLE] + v[:, _R_ANKLE])
    nose_v = v[:, _NOSE]
    span_px = ankle_v - nose_v
    if scores is not None:
        valid = (scores[:, _NOSE] > 0.3) & (scores[:, _L_ANKLE] > 0.3) & (scores[:, _R_ANKLE] > 0.3)
        valid_spans = span_px[valid & (span_px > 20.0)]
    else:
        valid_spans = span_px[span_px > 20.0]

    if valid_spans.size == 0:
        hip_v = 0.5 * (v[:, _L_HIP] + v[:, _R_HIP])
        fallback_spans = (hip_v - nose_v) * 2.65
        valid_spans = fallback_spans[fallback_spans > 20.0]

    median_span_px = float(np.median(valid_spans)) if valid_spans.size > 0 else float(h) * 0.35
    root_z = float(np.clip(fx * nominal_nose_to_ankle_m / max(median_span_px, 20.0), 1.8, 15.0))

    z_cam = root_z + raw_z_rel_m
    x_cam = (u - cx) / fx * z_cam
    y_cam = (v - cy) / fy * z_cam

    # Right-handed Z-up frame: +X forward (toward camera), +Y left, +Z up
    world_x = -raw_z_rel_m
    world_y = x_cam
    world_z = -y_cam
    return np.stack([world_x, world_y, world_z], axis=-1).astype(np.float32)


def coco133_to_smpl24(
    kpts_zup: np.ndarray,
    scores: np.ndarray | None = None,
) -> np.ndarray:
    """Map COCO-WholeBody-133 Z-up keypoints (T, 133, 3) to SMPL-24 joints (T, 24, 3)."""
    t_len = kpts_zup.shape[0]
    out = np.zeros((t_len, 24, 3), dtype=np.float32)

    l_hip = kpts_zup[:, _L_HIP]
    r_hip = kpts_zup[:, _R_HIP]
    pelvis = 0.5 * (l_hip + r_hip)

    l_sh = kpts_zup[:, _L_SHOULDER]
    r_sh = kpts_zup[:, _R_SHOULDER]
    sh_mid = 0.5 * (l_sh + r_sh)

    ear_mid = 0.5 * (kpts_zup[:, _L_EAR] + kpts_zup[:, _R_EAR])
    head = 0.5 * (kpts_zup[:, _NOSE] + ear_mid)
    neck = 0.75 * sh_mid + 0.25 * head

    spine1 = 0.72 * pelvis + 0.28 * sh_mid
    spine2 = 0.45 * pelvis + 0.55 * sh_mid
    spine3 = 0.18 * pelvis + 0.82 * sh_mid

    l_collar = 0.55 * spine3 + 0.45 * l_sh
    r_collar = 0.55 * spine3 + 0.45 * r_sh

    l_ankle = kpts_zup[:, _L_ANKLE]
    r_ankle = kpts_zup[:, _R_ANKLE]

    if kpts_zup.shape[1] >= 23:
        l_foot = 0.5 * (kpts_zup[:, _L_BIG_TOE] + kpts_zup[:, _L_SMALL_TOE])
        r_foot = 0.5 * (kpts_zup[:, _R_BIG_TOE] + kpts_zup[:, _R_SMALL_TOE])
    else:
        fwd = _normalize(np.cross(l_hip - r_hip, sh_mid - pelvis), np.broadcast_to([1.0, 0.0, 0.0], (t_len, 3)))
        l_foot = l_ankle + 0.14 * fwd
        r_foot = r_ankle + 0.14 * fwd

    l_wrist = kpts_zup[:, _L_WRIST]
    r_wrist = kpts_zup[:, _R_WRIST]
    l_elbow = kpts_zup[:, _L_ELBOW]
    r_elbow = kpts_zup[:, _R_ELBOW]

    if kpts_zup.shape[1] >= 133:
        l_hand = kpts_zup[:, _L_HAND_MCP]
        r_hand = kpts_zup[:, _R_HAND_MCP]
        if scores is not None:
            l_low = (scores[:, _L_HAND_MCP] < 0.25)[:, None]
            r_low = (scores[:, _R_HAND_MCP] < 0.25)[:, None]
            l_hand = np.where(l_low, l_wrist + 0.35 * (l_wrist - l_elbow), l_hand)
            r_hand = np.where(r_low, r_wrist + 0.35 * (r_wrist - r_elbow), r_hand)
    else:
        l_hand = l_wrist + 0.35 * (l_wrist - l_elbow)
        r_hand = r_wrist + 0.35 * (r_wrist - r_elbow)

    mapping = {
        0: pelvis,
        1: l_hip,
        2: r_hip,
        3: spine1,
        4: kpts_zup[:, _L_KNEE],
        5: kpts_zup[:, _R_KNEE],
        6: spine2,
        7: l_ankle,
        8: r_ankle,
        9: spine3,
        10: l_foot,
        11: r_foot,
        12: neck,
        13: l_collar,
        14: r_collar,
        15: head,
        16: l_sh,
        17: r_sh,
        18: l_elbow,
        19: r_elbow,
        20: l_wrist,
        21: r_wrist,
        22: l_hand,
        23: r_hand,
    }
    for idx, arr in mapping.items():
        out[:, idx] = arr
    return out


def compute_smpl24_orientations(
    smpl24: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute continuous global_orient (T, 3) and body_pose (T, 63) from SMPL-24 joints."""
    t_len = smpl24.shape[0]
    global_mats = np.repeat(np.eye(3, dtype=np.float64)[None, ...], 24, axis=0)
    # Shape (T, 24, 3, 3)
    frames = np.broadcast_to(global_mats[None, ...], (t_len, 24, 3, 3)).copy()

    pelvis_up = smpl24[:, 9] - smpl24[:, 0]
    hip_left = smpl24[:, 1] - smpl24[:, 2]
    sh_left = smpl24[:, 16] - smpl24[:, 17]

    frames[:, 0] = _orthonormal_frame(pelvis_up, hip_left, axis_order="z_up_y_left")
    torso_frame = _orthonormal_frame(smpl24[:, 12] - smpl24[:, 3], sh_left, axis_order="z_up_y_left")
    for j in (3, 6, 9, 12, 15):
        frames[:, j] = torso_frame

    pelvis_fwd = frames[:, 0, :, 0]
    torso_fwd = torso_frame[:, :, 0]

    # Legs (limb axis pointing downward from parent -> child, guide = forward)
    frames[:, 1] = _orthonormal_frame(smpl24[:, 1] - smpl24[:, 4], pelvis_fwd, axis_order="z_up_y_left")
    frames[:, 4] = _orthonormal_frame(smpl24[:, 4] - smpl24[:, 7], pelvis_fwd, axis_order="z_up_y_left")
    frames[:, 7] = _orthonormal_frame(smpl24[:, 10] - smpl24[:, 7], smpl24[:, 4] - smpl24[:, 7], axis_order="default")
    frames[:, 10] = frames[:, 7]

    frames[:, 2] = _orthonormal_frame(smpl24[:, 2] - smpl24[:, 5], pelvis_fwd, axis_order="z_up_y_left")
    frames[:, 5] = _orthonormal_frame(smpl24[:, 5] - smpl24[:, 8], pelvis_fwd, axis_order="z_up_y_left")
    frames[:, 8] = _orthonormal_frame(smpl24[:, 11] - smpl24[:, 8], smpl24[:, 5] - smpl24[:, 8], axis_order="default")
    frames[:, 11] = frames[:, 8]

    # Arms
    frames[:, 13] = torso_frame
    frames[:, 14] = torso_frame
    frames[:, 16] = _orthonormal_frame(smpl24[:, 18] - smpl24[:, 16], torso_fwd, axis_order="y_left_x_fwd")
    frames[:, 18] = _orthonormal_frame(smpl24[:, 20] - smpl24[:, 18], torso_fwd, axis_order="y_left_x_fwd")
    frames[:, 20] = _orthonormal_frame(smpl24[:, 22] - smpl24[:, 20], torso_fwd, axis_order="y_left_x_fwd")
    frames[:, 22] = frames[:, 20]

    frames[:, 17] = _orthonormal_frame(smpl24[:, 19] - smpl24[:, 17], torso_fwd, axis_order="y_right_x_fwd")
    frames[:, 19] = _orthonormal_frame(smpl24[:, 21] - smpl24[:, 19], torso_fwd, axis_order="y_right_x_fwd")
    frames[:, 21] = _orthonormal_frame(smpl24[:, 23] - smpl24[:, 21], torso_fwd, axis_order="y_right_x_fwd")
    frames[:, 23] = frames[:, 21]

    global_orient = _enforce_rotvec_continuity(
        R.from_matrix(frames[:, 0]).as_rotvec()
    )

    local_rotvecs = np.zeros((t_len, 21, 3), dtype=np.float32)
    for j in range(1, 22):
        parent = SMPL_24_PARENTS[j]
        r_rel = np.einsum("tji,tjk->tik", frames[:, parent], frames[:, j])
        local_rotvecs[:, j - 1] = _enforce_rotvec_continuity(
            R.from_matrix(r_rel).as_rotvec()
        )

    return global_orient, local_rotvecs.reshape(t_len, 63)


# Z-up (X fwd, Y left, Z up) -> LAFAN1 BVH Y-up (X left, Y up, Z fwd)
_ZUP_TO_YUP = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)

_LAFAN_SPEC: List[Tuple[str, int, int]] = [
    ("Hips", 0, -1),
    ("LeftUpLeg", 1, 0),
    ("LeftLeg", 4, 1),
    ("LeftFoot", 7, 4),
    ("LeftToe", 10, 7),
    ("RightUpLeg", 2, 0),
    ("RightLeg", 5, 2),
    ("RightFoot", 8, 5),
    ("RightToe", 11, 8),
    ("Spine", 3, 0),
    ("Spine1", 6, 3),
    ("Spine2", 9, 6),
    ("Neck", 12, 9),
    ("Head", 15, 12),
    ("LeftShoulder", 13, 9),
    ("LeftArm", 16, 13),
    ("LeftForeArm", 18, 16),
    ("LeftHand", 20, 18),
    ("RightShoulder", 14, 9),
    ("RightArm", 17, 14),
    ("RightForeArm", 19, 17),
    ("RightHand", 21, 19),
]


def export_lafan1_bvh(
    smpl24: np.ndarray,
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    root_transl: np.ndarray,
    fps: float,
    output_path: str | Path,
) -> Path:
    """Export SMPL-24 motion to LAFAN1-compatible BVH (Y-up, meters) for leju-gmr."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_len = smpl24.shape[0]

    # Rest-pose offsets in BVH Y-up frame from frame-0 median bone lengths
    pts_yup = smpl24 @ _ZUP_TO_YUP.T
    root_yup = root_transl @ _ZUP_TO_YUP.T
    med_pts = np.median(pts_yup, axis=0)

    children: Dict[int, List[Tuple[str, int]]] = {}
    for name, idx, parent in _LAFAN_SPEC:
        children.setdefault(parent, []).append((name, idx))

    def _emit_joint(lines: List[str], name: str, idx: int, parent: int, depth: int) -> None:
        indent = "  " * depth
        if parent == -1:
            lines.append(f"{indent}ROOT {name}")
            off = np.zeros(3)
            channels = "CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation"
        else:
            lines.append(f"{indent}JOINT {name}")
            off = med_pts[idx] - med_pts[parent]
            channels = "CHANNELS 3 Zrotation Yrotation Xrotation"
        lines.append(f"{indent}{{")
        lines.append(f"{indent}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        lines.append(f"{indent}  {channels}")
        kids = children.get(idx, [])
        if not kids:
            end_off = np.array([0.0, -0.05, 0.0]) if "Foot" not in name and "Toe" not in name else np.array([0.0, 0.0, 0.08])
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET {end_off[0]:.6f} {end_off[1]:.6f} {end_off[2]:.6f}")
            lines.append(f"{indent}  }}")
        else:
            for c_name, c_idx in kids:
                _emit_joint(lines, c_name, c_idx, idx, depth + 1)
        lines.append(f"{indent}}}")

    lines: List[str] = ["HIERARCHY"]
    _emit_joint(lines, "Hips", 0, -1, 0)
    lines.append("MOTION")
    lines.append(f"Frames: {t_len}")
    lines.append(f"Frame Time: {1.0 / fps:.6f}")

    # Convert root global_orient and local body_pose into BVH Y-up Euler ZYX
    r_conv = R.from_matrix(_ZUP_TO_YUP)
    r_root = r_conv * R.from_rotvec(global_orient)
    euler_root = r_root.as_euler("ZYX", degrees=True)

    bp = body_pose.reshape(t_len, 21, 3)
    euler_joints: Dict[int, np.ndarray] = {}
    for _, idx, parent in _LAFAN_SPEC:
        if parent == -1:
            continue
        r_loc = r_conv * R.from_rotvec(bp[:, idx - 1]) * r_conv.inv()
        euler_joints[idx] = r_loc.as_euler("ZYX", degrees=True)

    order_indices = [idx for _, idx, parent in _LAFAN_SPEC if parent != -1]
    for t in range(t_len):
        vals: List[str] = [
            f"{root_yup[t, 0]:.5f}",
            f"{root_yup[t, 1]:.5f}",
            f"{root_yup[t, 2]:.5f}",
            f"{euler_root[t, 0]:.4f}",
            f"{euler_root[t, 1]:.4f}",
            f"{euler_root[t, 2]:.4f}",
        ]
        for idx in order_indices:
            e = euler_joints[idx][t]
            vals.extend((f"{e[0]:.4f}", f"{e[1]:.4f}", f"{e[2]:.4f}"))
        lines.append(" ".join(vals))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
