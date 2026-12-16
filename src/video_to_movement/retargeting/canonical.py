"""Robot-agnostic gravity-aligned canonical representation and feasibility envelope."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from video_to_movement.common import HumanMotionData, detect_human_foot_contacts_hysteresis

from .config import UnifiedKinodynamicConfig


@dataclass
class CanonicalMotionTargets:
    """Scale- and drift-invariant local motion targets for unified kinodynamic retargeting."""

    fps: float
    t_len: int
    leg_scale: float
    l_uarm_dir: np.ndarray
    l_farm_dir: np.ndarray
    r_uarm_dir: np.ndarray
    r_farm_dir: np.ndarray
    l_ankle_rel: np.ndarray
    r_ankle_rel: np.ndarray
    pelvis_yaw: np.ndarray
    torso_yaw: np.ndarray
    torso_up: np.ndarray
    foot_fwd_xy: np.ndarray
    macro_vel_xy: np.ndarray
    pelvis_z_target: np.ndarray
    contact_prob: np.ndarray
    flight_clearance_m: np.ndarray
    w_vis: np.ndarray
    w_biped: np.ndarray
    leveled_keypoints_3d: np.ndarray
    stats: Dict[str, float]


def _unit_rows(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if fallback is None:
        fallback = np.zeros_like(v)
        fallback[..., -1] = 1.0
    return np.where(n > 1e-6, v / np.maximum(n, 1e-6), fallback)


def _estimate_global_gravity_rotation(
    k3: np.ndarray,
    fps: float,
    max_corr_deg: float,
) -> tuple[np.ndarray, float]:
    """Single rigid 3x3 rotation aligning estimated gravity vertical to world +Z."""
    t_len = k3.shape[0]
    dt = 1.0 / max(fps, 1.0)
    if t_len < 6:
        return np.eye(3), 0.0

    sh_mid = 0.5 * (k3[:, 16] + k3[:, 17])
    ank_mid = 0.5 * (k3[:, 7] + k3[:, 8])
    pel = k3[:, 0]

    pel_spd = np.linalg.norm(np.gradient(pel, dt, axis=0), axis=1)
    calm = pel_spd <= float(np.percentile(pel_spd, 40.0))
    up_col = np.median(_unit_rows(sh_mid[calm] - ank_mid[calm]), axis=0)
    up_col /= max(float(np.linalg.norm(up_col)), 1e-6)
    up_torso = np.median(_unit_rows(sh_mid[calm] - pel[calm]), axis=0)
    up_torso /= max(float(np.linalg.norm(up_torso)), 1e-6)
    up_est = 0.70 * up_col + 0.30 * up_torso
    up_est /= max(float(np.linalg.norm(up_est)), 1e-6)

    contacts, _ = detect_human_foot_contacts_hysteresis(k3, fps)
    pts = []
    for t in range(t_len):
        if contacts[t, 0] > 0.5:
            pts.append(0.5 * (k3[t, 7] + k3[t, 10]))
        if contacts[t, 1] > 0.5:
            pts.append(0.5 * (k3[t, 8] + k3[t, 11]))
    if len(pts) >= 25:
        arr = np.asarray(pts, dtype=np.float64)
        if float(np.linalg.norm(arr[:, :2].max(0) - arr[:, :2].min(0))) > 0.7:
            arr_c = arr - np.median(arr, axis=0, keepdims=True)
            _, svals, vt = np.linalg.svd(arr_c, full_matrices=False)
            if svals[1] > 0.15:
                n_pl = vt[2] if vt[2, 2] >= 0 else -vt[2]
                if float(np.rad2deg(np.arccos(np.clip(n_pl[2], -1.0, 1.0)))) < 25.0:
                    up_est = 0.45 * n_pl + 0.55 * up_est
                    up_est /= max(float(np.linalg.norm(up_est)), 1e-6)

    z_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tilt = float(np.arccos(np.clip(np.dot(up_est, z_w), -1.0, 1.0)))
    if np.rad2deg(tilt) < 1.2:
        return np.eye(3), 0.0
    corr = min(tilt, float(np.deg2rad(max_corr_deg)))
    axis = np.cross(up_est, z_w)
    an = float(np.linalg.norm(axis))
    if an < 1e-6:
        return np.eye(3), 0.0
    R = Rotation.from_rotvec((axis / an) * corr).as_matrix()
    return R, float(np.rad2deg(corr))


def _smooth_rate_limit_angle(angle: np.ndarray, dt: float, max_rate: float) -> np.ndarray:
    """Closed-loop tanh rate limiter that caps angular rate while catching up after fast turns."""
    if angle.size <= 1 or max_rate <= 0.0:
        return angle.copy()
    out = np.empty_like(angle)
    out[0] = angle[0]
    step_cap = max_rate * dt
    for t in range(angle.size - 1):
        err = angle[t + 1] - out[t]
        out[t + 1] = out[t] + step_cap * np.tanh(err / step_cap)
    return out


def extract_canonical_targets(
    human: HumanMotionData,
    *,
    nominal_leg_length_m: float,
    cfg: UnifiedKinodynamicConfig,
) -> CanonicalMotionTargets:
    """Convert SMPL-24 HumanMotionData into decoupled, physically-enveloped canonical targets."""
    if human.keypoints_3d is None or human.keypoints_3d.ndim != 3 or human.keypoints_3d.shape[1] < 24:
        raise ValueError("Unified kinodynamic retargeting requires SMPL-24 keypoints_3d (T, 24, 3)")

    k_raw = np.asarray(human.keypoints_3d, dtype=np.float64).copy()
    fps = float(human.fps)
    dt = 1.0 / max(fps, 1.0)
    t_len = k_raw.shape[0]

    # 1. Single rigid gravity leveling
    R_grav, grav_deg = _estimate_global_gravity_rotation(k_raw, fps, cfg.max_gravity_corr_deg)
    piv = k_raw[0, 0].copy()
    k3 = (k_raw - piv[None, None, :]) @ R_grav.T + piv[None, None, :]

    # 2. Continuous visual consistency weight w_vis(t) in [0, 1]
    bone_strain = np.zeros(t_len, dtype=np.float64)
    for p, c in ((1, 4), (2, 5), (4, 7), (5, 8), (16, 18), (17, 19), (18, 20), (19, 21)):
        bl = np.linalg.norm(k3[:, c] - k3[:, p], axis=1)
        med = max(float(np.median(bl)), 0.05)
        bone_strain = np.maximum(bone_strain, np.abs(bl - med) / med)

    if t_len >= 2:
        pel_vel = np.linalg.norm(np.gradient(k3[:, 0], dt, axis=0), axis=1)
    else:
        pel_vel = np.zeros(t_len, dtype=np.float64)
    pel_med = float(np.median(pel_vel))
    pel_mad = float(np.median(np.abs(pel_vel - pel_med))) + 0.25
    vel_z = np.maximum(0.0, (pel_vel - (pel_med + 4.0 * pel_mad)) / (2.0 * pel_mad))

    hip_vec = k3[:, 1, :2] - k3[:, 2, :2]
    raw_pyaw = np.unwrap(np.arctan2(hip_vec[:, 1], hip_vec[:, 0]))
    dyaw_deg = np.rad2deg(np.abs(np.gradient(raw_pyaw, dt))) if t_len >= 2 else np.zeros(t_len)
    flip_z = np.maximum(0.0, (dyaw_deg - 360.0) / 200.0)

    w_vis_raw = np.exp(-((bone_strain / 0.14) ** 2 + 0.6 * (vel_z ** 2) + 0.8 * (flip_z ** 2)))
    w_vis = np.clip(gaussian_filter1d(w_vis_raw, sigma=1.2, mode="nearest"), 0.08, 1.0)

    # 3. Continuous bipedal manifold confidence w_biped(t) in [0, 1]
    l_foot_z = np.minimum(k3[:, 7, 2], k3[:, 10, 2])
    r_foot_z = np.minimum(k3[:, 8, 2], k3[:, 11, 2])
    min_fz = np.minimum(l_foot_z, r_foot_z)
    h_pel_above_foot = k3[:, 0, 2] - min_fz
    nom_h = max(float(np.percentile(h_pel_above_foot, 75.0)), 0.55)
    h_ratio = h_pel_above_foot / nom_h

    sh_mid = 0.5 * (k3[:, 16] + k3[:, 17])
    torso_up_raw = _unit_rows(sh_mid - k3[:, 0])
    torso_tilt_deg = np.rad2deg(np.arccos(np.clip(torso_up_raw[:, 2], -1.0, 1.0)))

    w_h = 1.0 / (1.0 + np.exp(-14.0 * (h_ratio - 0.58)))
    w_t = 1.0 / (1.0 + np.exp(0.14 * (torso_tilt_deg - 36.0)))
    w_biped = np.clip(gaussian_filter1d(w_h * w_t, sigma=2.0, mode="nearest"), 0.02, 1.0)

    # 4. Morphology leg scale from calm upright frames
    upright_mask = (w_biped > 0.5) & (w_vis > 0.5)
    if int(np.sum(upright_mask)) < 5:
        upright_mask = np.ones(t_len, dtype=bool)
    human_leg_len = float(
        np.median(k3[upright_mask, 0, 2] - 0.5 * (k3[upright_mask, 7, 2] + k3[upright_mask, 8, 2]))
    )
    leg_scale = float(np.clip(nominal_leg_length_m / max(human_leg_len, 0.35), 0.55, 1.15))

    # 5. Soft foot contacts & local floor removal for visualization/eval
    hard_contacts, h_clr = detect_human_foot_contacts_hysteresis(k3, fps)
    c_prob = np.column_stack([
        np.clip(gaussian_filter1d(hard_contacts[:, 0], sigma=1.2, mode="nearest"), 0.0, 1.0),
        np.clip(gaussian_filter1d(hard_contacts[:, 1], sigma=1.2, mode="nearest"), 0.0, 1.0),
    ])
    both_air = (hard_contacts[:, 0] < 0.5) & (hard_contacts[:, 1] < 0.5)
    flight_clr = gaussian_filter1d(
        np.where(both_air, np.minimum(h_clr[:, 0], h_clr[:, 1]) * leg_scale, 0.0),
        sigma=1.0,
        mode="nearest",
    )

    floor_est = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        vs = [v for s, v in ((0, l_foot_z[t]), (1, r_foot_z[t])) if hard_contacts[t, s] > 0.5]
        if vs:
            floor_est[t] = float(np.min(vs))
    idx = np.arange(t_len)
    if np.any(np.isfinite(floor_est)):
        valid = np.isfinite(floor_est)
        f_sm = gaussian_filter1d(
            np.interp(idx, idx[valid], floor_est[valid]),
            sigma=max(1.5, 0.08 * fps),
            mode="nearest",
        )
    else:
        f_sm = np.full(t_len, float(np.percentile(min_fz, 5.0)))
    k3_floor = k3.copy()
    k3_floor[:, :, 2] -= f_sm[:, None]

    # 6. Local unit limb directions & pelvis-relative foot targets
    sig_dir = 0.8

    def _smooth_unit(vec: np.ndarray) -> np.ndarray:
        u = _unit_rows(vec)
        if t_len >= 5:
            u = _unit_rows(gaussian_filter1d(u, sigma=sig_dir, axis=0, mode="nearest"))
        return u

    l_uarm_dir = _smooth_unit(k3[:, 18] - k3[:, 16])
    l_farm_dir = _smooth_unit(k3[:, 20] - k3[:, 18])
    r_uarm_dir = _smooth_unit(k3[:, 19] - k3[:, 17])
    r_farm_dir = _smooth_unit(k3[:, 21] - k3[:, 19])

    if cfg.use_sole_center_target:
        l_fc_h = 0.5 * (k3[:, 7] + k3[:, 10])
        r_fc_h = 0.5 * (k3[:, 8] + k3[:, 11])
        l_ank_rel = gaussian_filter1d((l_fc_h - k3[:, 0]) * leg_scale, sigma=sig_dir, axis=0, mode="nearest")
        r_ank_rel = gaussian_filter1d((r_fc_h - k3[:, 0]) * leg_scale, sigma=sig_dir, axis=0, mode="nearest")
    else:
        l_ank_rel = gaussian_filter1d((k3[:, 7] - k3[:, 0]) * leg_scale, sigma=sig_dir, axis=0, mode="nearest")
        r_ank_rel = gaussian_filter1d((k3[:, 8] - k3[:, 0]) * leg_scale, sigma=sig_dir, axis=0, mode="nearest")

    hip_lr = k3[:, 1, :2] - k3[:, 2, :2]
    pel_fwd_xy = np.column_stack([hip_lr[:, 1], -hip_lr[:, 0]])
    pelvis_yaw = np.unwrap(np.arctan2(pel_fwd_xy[:, 1], pel_fwd_xy[:, 0]))
    pelvis_yaw = gaussian_filter1d(pelvis_yaw, sigma=1.2, mode="nearest")

    sh_lr = k3[:, 16, :2] - k3[:, 17, :2]
    tor_fwd_xy = np.column_stack([sh_lr[:, 1], -sh_lr[:, 0]])
    torso_yaw = np.unwrap(np.arctan2(tor_fwd_xy[:, 1], tor_fwd_xy[:, 0]))
    torso_yaw = gaussian_filter1d(torso_yaw, sigma=1.2, mode="nearest")

    lf_xy = _unit_rows(k3[:, 10, :2] - k3[:, 7, :2], fallback=np.tile([1.0, 0.0], (t_len, 1)))
    rf_xy = _unit_rows(k3[:, 11, :2] - k3[:, 8, :2], fallback=np.tile([1.0, 0.0], (t_len, 1)))
    foot_fwd_xy = np.stack([lf_xy, rf_xy], axis=1)

    pel_xy_smooth = gaussian_filter1d(k3[:, 0, :2], sigma=max(2.0, 0.10 * fps), axis=0, mode="nearest")
    macro_vel_xy = np.diff(pel_xy_smooth, axis=0) / dt * leg_scale if t_len > 1 else np.zeros((0, 2))
    if macro_vel_xy.shape[0] > 0:
        v_norm = np.linalg.norm(macro_vel_xy, axis=1, keepdims=True)
        v_cap = max(cfg.max_planar_speed_m_s, 1e-3)
        v_scale = np.where(
            v_norm > 1e-6,
            (v_cap * np.tanh(v_norm / v_cap)) / np.maximum(v_norm, 1e-6),
            1.0,
        )
        macro_vel_xy = macro_vel_xy * v_scale

    if cfg.max_yaw_rate_rad_s > 0.0 and t_len > 1:
        pelvis_yaw_lim = _smooth_rate_limit_angle(pelvis_yaw, dt, cfg.max_yaw_rate_rad_s)
        dyaw = pelvis_yaw_lim - pelvis_yaw
        c_dy = np.cos(dyaw)
        s_dy = np.sin(dyaw)

        def _rot_z_3d(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            out[:, 0] = c_dy * arr[:, 0] - s_dy * arr[:, 1]
            out[:, 1] = s_dy * arr[:, 0] + c_dy * arr[:, 1]
            return out

        def _rot_z_2d(arr: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
            out = arr.copy()
            out[..., 0] = c * arr[..., 0] - s * arr[..., 1]
            out[..., 1] = s * arr[..., 0] + c * arr[..., 1]
            return out

        l_uarm_dir = _rot_z_3d(l_uarm_dir)
        l_farm_dir = _rot_z_3d(l_farm_dir)
        r_uarm_dir = _rot_z_3d(r_uarm_dir)
        r_farm_dir = _rot_z_3d(r_farm_dir)
        l_ank_rel = _rot_z_3d(l_ank_rel)
        r_ank_rel = _rot_z_3d(r_ank_rel)
        torso_up_raw = _rot_z_3d(torso_up_raw)
        foot_fwd_xy = _rot_z_2d(foot_fwd_xy, c_dy[:, None], s_dy[:, None])
        dy_mid = 0.5 * (dyaw[:-1] + dyaw[1:])
        macro_vel_xy = _rot_z_2d(macro_vel_xy, np.cos(dy_mid), np.sin(dy_mid))

        waist_rel = np.clip(torso_yaw - pelvis_yaw, -0.85, 0.85)
        pelvis_yaw = pelvis_yaw_lim
        torso_yaw = pelvis_yaw + waist_rel

    pel_z_raw = k3_floor[:, 0, 2] * leg_scale
    pel_z_target = np.clip(
        gaussian_filter1d(pel_z_raw, sigma=1.0, mode="nearest"),
        cfg.min_pelvis_z_m,
        cfg.max_pelvis_z_m,
    )

    stats = {
        "gravity_level_deg": grav_deg,
        "leg_scale": leg_scale,
        "mean_w_vis": float(np.mean(w_vis)),
        "mean_w_biped": float(np.mean(w_biped)),
        "low_biped_frac": float(np.mean(w_biped < 0.3)),
    }
    return CanonicalMotionTargets(
        fps=fps,
        t_len=t_len,
        leg_scale=leg_scale,
        l_uarm_dir=l_uarm_dir,
        l_farm_dir=l_farm_dir,
        r_uarm_dir=r_uarm_dir,
        r_farm_dir=r_farm_dir,
        l_ankle_rel=l_ank_rel,
        r_ankle_rel=r_ank_rel,
        pelvis_yaw=pelvis_yaw,
        torso_yaw=torso_yaw,
        torso_up=torso_up_raw,
        foot_fwd_xy=foot_fwd_xy,
        macro_vel_xy=macro_vel_xy,
        pelvis_z_target=pel_z_target,
        contact_prob=c_prob,
        flight_clearance_m=flight_clr,
        w_vis=w_vis,
        w_biped=w_biped,
        leveled_keypoints_3d=k3_floor,
        stats=stats,
    )
