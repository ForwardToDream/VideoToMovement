"""Flight-clearance and floor-plane detrending utilities for SMPL-24 Z-up motion."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter

_FOOT_LANDMARK_INDICES = (7, 8, 10, 11)  # L/R ankle, L/R toe
_PELVIS_IDX = 0
_L_SH_IDX = 16
_R_SH_IDX = 17


def fit_floor_plane_heights(keypoints_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a gentle floor reference surface z(x, y) to detrend monocular camera tilt.

    Returns:
        foot_heights_4: (T, 4) height of [L_ank, R_ank, L_toe, R_toe] above fitted floor.
        min_foot_height: (T,) per-frame minimum foot landmark height above fitted floor.
    """
    pts = np.asarray(keypoints_3d, dtype=np.float64)
    f_pts = pts[:, _FOOT_LANDMARK_INDICES, :]  # (T, 4, 3)
    t_len = f_pts.shape[0]
    if t_len == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    low_idx = np.argmin(f_pts[:, :, 2], axis=1)
    low = f_pts[np.arange(t_len), low_idx]  # (T, 3)
    if t_len < 10:
        z0 = float(np.min(low[:, 2]))
        heights = f_pts[:, :, 2] - z0
        return heights, np.min(heights, axis=1)

    design = np.column_stack([np.ones(t_len, dtype=np.float64), low[:, 0], low[:, 1]])
    reg = np.diag([1e-6, 0.5, 0.5])
    weights = np.ones(t_len, dtype=np.float64)
    coef = np.zeros(3, dtype=np.float64)

    for _ in range(10):
        xtw = design.T * weights[None, :]
        coef = np.linalg.solve(xtw @ design + reg, xtw @ low[:, 2])
        coef[1] = float(np.clip(coef[1], -0.18, 0.18))  # cap ~ +/-10 deg pitch
        coef[2] = float(np.clip(coef[2], -0.18, 0.18))  # cap ~ +/-10 deg roll
        res = low[:, 2] - design @ coef
        # Asymmetric Huber: penalize below-plane residuals strongly, downweight airborne feet
        weights = np.where(res < 0.0, 2.5, 1.0 / np.maximum(1.0, (res / 0.018) ** 2))

    plane_z = coef[0] + coef[1] * f_pts[:, :, 0] + coef[2] * f_pts[:, :, 1]
    heights = f_pts[:, :, 2] - plane_z
    return heights, np.min(heights, axis=1)


def compute_local_floor_baseline(
    min_foot_height: np.ndarray,
    fps: float,
    window_s: float = 1.8,
) -> np.ndarray:
    """Estimate slowly drifting floor reference via rolling 20th-percentile envelope."""
    fz = np.asarray(min_foot_height, dtype=np.float64)
    t_len = fz.shape[0]
    if t_len == 0:
        return np.zeros((0,), dtype=np.float64)
    if t_len < 6:
        return np.full(t_len, float(np.min(fz)), dtype=np.float64)

    win = max(15, int(round(float(window_s) * max(float(fps), 1.0))))
    if win % 2 == 0:
        win += 1
    win = min(win, t_len if t_len % 2 == 1 else max(1, t_len - 1))
    env_raw = percentile_filter(fz, percentile=20, size=win, mode="nearest")
    sigma = max(2.0, 0.25 * max(float(fps), 1.0))
    return gaussian_filter1d(env_raw, sigma=sigma, mode="nearest")


def estimate_smpl24_flight_clearance(
    keypoints_3d: np.ndarray,
    fps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate true airborne phases (jumps/hops/flips) from stance and single-leg lifts.

    Returns:
        flight_clearance_m: (T,) smooth true airborne foot height above floor [m] (0 when grounded).
        is_airborne: (T,) boolean mask marking confirmed flight arcs.
        local_floor_baseline: (T,) local floor baseline after plane detrending [m].
    """
    kp = np.asarray(keypoints_3d, dtype=np.float64)
    t_len = kp.shape[0]
    if t_len == 0:
        return (
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=np.float64),
        )

    _, fz = fit_floor_plane_heights(kp)
    base = compute_local_floor_baseline(fz, fps)
    if t_len < 6:
        return np.zeros(t_len, dtype=np.float64), np.zeros(t_len, dtype=bool), base

    dt = 1.0 / max(float(fps), 1e-3)
    lift = np.maximum(0.0, fz - base)

    pz = gaussian_filter1d(kp[:, _PELVIS_IDX, 2], sigma=max(1.0, 0.05 * fps), mode="nearest")
    pvz = np.gradient(pz, dt)
    paz = np.gradient(pvz, dt)

    torso = 0.5 * (kp[:, _L_SH_IDX, :] + kp[:, _R_SH_IDX, :]) - kp[:, _PELVIS_IDX, :]
    torso_len = np.linalg.norm(torso, axis=1)
    torso_up_z = np.where(
        torso_len > 1e-4,
        torso[:, 2] / np.maximum(torso_len, 1e-6),
        1.0,
    )

    # Confirm flight cores via ballistic acceleration (a_z < -3 m/s^2), high jump (>120 mm), or flip inversion
    core = (
        ((lift > 0.035) & (paz < -3.0))
        | (lift > 0.120)
        | ((torso_up_z < 0.5) & (lift > 0.050))
    )
    for k in range(1, t_len - 1):
        if not core[k] and core[k - 1] and core[k + 1]:
            core[k] = True

    clearance = np.zeros(t_len, dtype=np.float64)
    is_air = np.zeros(t_len, dtype=bool)
    max_exp = max(3, int(round(0.30 * max(float(fps), 1.0))))

    i = 0
    while i < t_len:
        if not core[i]:
            i += 1
            continue
        j = i
        while j < t_len and core[j]:
            j += 1
        if (j - i) >= 3:
            s0 = i
            while (
                s0 > max(0, i - max_exp)
                and fz[s0 - 1] <= fz[s0] + 0.004
                and lift[s0] > 0.008
            ):
                s0 -= 1
            s1 = j - 1
            while (
                s1 < min(t_len - 1, j - 1 + max_exp)
                and fz[s1 + 1] <= fz[s1] + 0.004
                and lift[s1] > 0.008
            ):
                s1 += 1
            chord = np.linspace(fz[s0], fz[s1], s1 - s0 + 1)
            seg_h = np.maximum(0.0, fz[s0 : s1 + 1] - chord)
            peak_h = float(np.max(seg_h))
            dur_s = float(s1 - s0) / max(float(fps), 1.0)
            # Enforce ballistic duration-height consistency (h ~ (1/8) g T^2) to reject slow knee-bounces
            is_ballistic_arch = dur_s <= 0.45 and peak_h >= 0.20 * (9.81 / 8.0) * (dur_s ** 2)
            if peak_h >= 0.045 and (peak_h >= 0.120 or is_ballistic_arch):
                clearance[s0 : s1 + 1] = np.maximum(clearance[s0 : s1 + 1], seg_h)
                is_air[s0 : s1 + 1] = True
        i = j

    if np.any(is_air):
        clearance = gaussian_filter1d(clearance, sigma=1.2, mode="nearest")
        clearance[~is_air] = 0.0
    return clearance, is_air, base
