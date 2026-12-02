"""Post-processing for stationary-camera human motion: ground alignment, filtering, and foot contacts."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .config import FootContactConfig, PostprocessConfig

# Indices inside COCO-WholeBody-133 (Z-up)
_L_ANKLE, _R_ANKLE = 15, 16
_L_BIG_TOE, _L_HEEL = 17, 19
_R_BIG_TOE, _R_HEEL = 20, 22


def smooth_one_euro(
    signal: np.ndarray,
    fps: float,
    min_cutoff_hz: float = 1.5,
    beta: float = 0.05,
    d_cutoff_hz: float = 1.0,
) -> np.ndarray:
    """Vectorized One-Euro low-pass filter along axis 0."""
    if signal.shape[0] < 2:
        return signal.copy()

    dt = 1.0 / max(fps, 1e-3)
    out = signal.astype(np.float64).copy()
    dx_prev = np.zeros_like(out[0])

    def _alpha(cutoff: np.ndarray | float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / dt)

    a_d = _alpha(d_cutoff_hz)
    for t in range(1, out.shape[0]):
        dx = (signal[t] - out[t - 1]) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        cutoff = min_cutoff_hz + beta * np.abs(dx_hat)
        a = _alpha(cutoff)
        out[t] = a * signal[t] + (1.0 - a) * out[t - 1]
        dx_prev = dx_hat
    return out.astype(signal.dtype)


def apply_temporal_filter(
    arr: np.ndarray,
    fps: float,
    method: str = "one_euro",
    min_cutoff_hz: float = 1.5,
    beta: float = 0.05,
) -> np.ndarray:
    """Apply optional temporal smoothing along axis 0."""
    if arr.shape[0] < 5:
        return arr.copy()
    if method == "savgol":
        win = min(11, arr.shape[0] if arr.shape[0] % 2 == 1 else arr.shape[0] - 1)
        if win >= 5:
            return savgol_filter(arr, window_length=win, polyorder=3, axis=0).astype(arr.dtype)
        return arr.copy()
    return smooth_one_euro(arr, fps=fps, min_cutoff_hz=min_cutoff_hz, beta=beta)


def align_inplace_ground_and_root(
    kpts_zup: np.ndarray,
    cfg: PostprocessConfig,
    fps: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Align Z-up 3D keypoints onto z=0 ground plane and clamp stationary XY bounds.

    Returns (aligned_kpts_zup, root_transl_pelvis).
    """
    pts = kpts_zup.astype(np.float32).copy()
    if cfg.pre_filter_enabled:
        pts = apply_temporal_filter(
            pts,
            fps=fps,
            method=cfg.pre_filter_method,
            min_cutoff_hz=cfg.pre_filter_min_cutoff_hz,
            beta=cfg.pre_filter_beta,
        )

    # Remove static camera sagittal pitch tilt so upright posture aligns with +Z gravity
    if cfg.align_ground_z and pts.shape[1] >= 17:
        mid_sh = 0.5 * (pts[:, 5] + pts[:, 6])
        mid_ank = 0.5 * (pts[:, _L_ANKLE] + pts[:, _R_ANKLE])
        dx = float(np.median(mid_sh[:, 0] - mid_ank[:, 0]))
        dz = float(np.median(mid_sh[:, 2] - mid_ank[:, 2]))
        pitch = float(
            np.clip(
                np.arctan2(dx, max(dz, 0.2)),
                np.deg2rad(-25.0),
                np.deg2rad(25.0),
            )
        )
        if abs(pitch) > 1e-4:
            pivot = np.median(mid_ank, axis=0)
            rel = pts - pivot[None, None, :]
            c, s = np.cos(pitch), np.sin(pitch)
            x_new = c * rel[..., 0] - s * rel[..., 2]
            z_new = s * rel[..., 0] + c * rel[..., 2]
            pts[..., 0] = x_new + pivot[0]
            pts[..., 2] = z_new + pivot[2]

    pelvis = 0.5 * (pts[:, 11] + pts[:, 12])  # (T, 3)

    if cfg.center_initial_xy:
        xy0 = pelvis[0, :2].copy()
        pts[:, :, :2] -= xy0[None, None, :]
        pelvis = 0.5 * (pts[:, 11] + pts[:, 12])

    if cfg.detrend_xy_drift and pts.shape[0] >= 4:
        t_axis = np.arange(pts.shape[0], dtype=np.float32)
        for dim in (0, 1):
            slope, intercept = np.polyfit(t_axis, pelvis[:, dim], 1)
            drift = slope * t_axis + intercept - pelvis[0, dim]
            pts[:, :, dim] -= drift[:, None]
        pelvis = 0.5 * (pts[:, 11] + pts[:, 12])

    # Clamp abnormal monocular XY depth excursions beyond stationary dance radius
    xy_norm = np.linalg.norm(pelvis[:, :2], axis=-1)
    max_r = max(cfg.max_expected_xy_radius_m, 0.1)
    over = xy_norm > max_r
    if np.any(over):
        scale = np.where(over, max_r / np.maximum(xy_norm, 1e-6), 1.0)
        excess = pelvis[:, :2] * (1.0 - scale[:, None])
        pts[:, :, :2] -= excess[:, None, :]

    if cfg.align_ground_z:
        foot_indices = (
            [_L_ANKLE, _R_ANKLE, _L_BIG_TOE, _L_HEEL, _R_BIG_TOE, _R_HEEL]
            if pts.shape[1] >= 23
            else [_L_ANKLE, _R_ANKLE]
        )
        foot_z = pts[:, foot_indices, 2]
        ground_z = float(np.percentile(np.min(foot_z, axis=1), 5.0))
        pts[:, :, 2] -= ground_z

    root_transl = 0.5 * (pts[:, 11] + pts[:, 12])
    return pts, root_transl.astype(np.float32)


def _compute_side_contact(
    foot_pts: np.ndarray,
    fps: float,
    cfg: FootContactConfig,
) -> np.ndarray:
    """Compute binary contact vector (T,) from one foot's Z-up 3D landmarks (T, F, 3)."""
    t_len = foot_pts.shape[0]
    dt = 1.0 / max(fps, 1e-3)
    min_z = np.min(foot_pts[:, :, 2], axis=1)
    min_z_rel = min_z - float(np.percentile(min_z, 5.0))

    mean_pt = np.mean(foot_pts, axis=1)
    if t_len >= 5:
        win_x = min(7, t_len if t_len % 2 == 1 else t_len - 1)
        win_yz = min(5, t_len if t_len % 2 == 1 else t_len - 1)
        if win_x >= 5:
            mean_pt[:, 0] = savgol_filter(mean_pt[:, 0], window_length=win_x, polyorder=2)
        if win_yz >= 5:
            mean_pt[:, 1:] = savgol_filter(mean_pt[:, 1:], window_length=win_yz, polyorder=2, axis=0)

    vel = np.zeros(t_len, dtype=np.float32)
    if t_len > 1:
        diff = np.diff(mean_pt, axis=0) / dt
        disp = np.sqrt(0.35 * diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2)
        vel[1:] = disp
        vel[0] = disp[0]

    v_on = cfg.velocity_threshold_m_s
    v_off = v_on + cfg.hysteresis_margin * 2.0
    h_on = cfg.height_threshold_m
    h_off = h_on + cfg.hysteresis_margin

    state = False
    raw = np.zeros(t_len, dtype=bool)
    for t in range(t_len):
        if not state:
            if min_z_rel[t] <= h_on and vel[t] <= v_on:
                state = True
        else:
            if min_z_rel[t] > h_off or vel[t] > v_off:
                state = False
        raw[t] = state

    min_len = max(1, int(cfg.min_stance_frames))
    cleaned = raw.copy()
    i = 0
    while i < t_len:
        j = i
        while j < t_len and cleaned[j] == cleaned[i]:
            j += 1
        if (j - i) < min_len and i > 0 and j < t_len:
            cleaned[i:j] = cleaned[i - 1]
        i = j
    return cleaned.astype(np.float32)


def estimate_foot_contact(
    kpts_zup: np.ndarray,
    fps: float,
    cfg: FootContactConfig | None = None,
) -> np.ndarray:
    """Estimate binary [left, right] foot-ground contact (T, 2) from COCO-133 Z-up."""
    cfg = cfg or FootContactConfig()
    t_len = kpts_zup.shape[0]
    if t_len == 0:
        return np.zeros((0, 2), dtype=np.float32)

    has_toes = kpts_zup.shape[1] >= 23
    sides = (
        [_L_ANKLE, _L_BIG_TOE, _L_HEEL] if has_toes else [_L_ANKLE],
        [_R_ANKLE, _R_BIG_TOE, _R_HEEL] if has_toes else [_R_ANKLE],
    )
    contacts = np.zeros((t_len, 2), dtype=np.float32)
    for col, idxs in enumerate(sides):
        contacts[:, col] = _compute_side_contact(kpts_zup[:, idxs, :], fps, cfg)
    return contacts


def estimate_smpl24_foot_contact(
    smpl24_zup: np.ndarray,
    fps: float,
    cfg: FootContactConfig | None = None,
) -> np.ndarray:
    """Estimate binary [left, right] foot-ground contact (T, 2) from SMPL-24 Z-up."""
    cfg = cfg or FootContactConfig()
    t_len = smpl24_zup.shape[0]
    if t_len == 0:
        return np.zeros((0, 2), dtype=np.float32)

    contacts = np.zeros((t_len, 2), dtype=np.float32)
    # SMPL-24 left ankle/foot = (7, 10), right ankle/foot = (8, 11)
    for col, idxs in enumerate(([7, 10], [8, 11])):
        contacts[:, col] = _compute_side_contact(smpl24_zup[:, idxs, :], fps, cfg)
    return contacts
