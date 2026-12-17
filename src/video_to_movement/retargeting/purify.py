"""Zero-phase Empirical-Bayes perception purification & continuous per-limb observability.

Designed for degraded monocular 3D human keypoints (partial lower-body occlusion,
high-frequency depth tremor, 1-3 frame teleports, or L<->R identity flips):
  1. Estimates per-joint, per-axis noise floor via Donoho's robust MAD estimator on
     second differences — clean trajectories pass through with zero distortion.
  2. Surgically despikes transient outliers via 5-frame rolling median Huber weights.
  3. Applies SNR-adaptive zero-phase Gaussian smoothing only where noise exceeds the
     clean floor.
  4. Computes continuous per-limb geometric observability o_g(t) in [0, 1] (zero if/else)
     and smoothly completes severely corrupted/unobserved lower limbs toward balanced
     heading-aligned standing geometry while preserving upper-body expressiveness.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d


def compute_offline_limb_observability(
    k3: np.ndarray,
    fps: float,
    *,
    leg_inversion_z_m: float = -0.10,
) -> Dict[str, np.ndarray]:
    """Zero-phase continuous per-limb geometric observability in [0, 1].

    Uses ``leg_inversion_z_m = -0.10`` so legitimate high dance kicks remain intact while
    anatomically impossible folded/inverted hallucinations decay smoothly toward 0.
    """
    t_len = int(k3.shape[0])
    dt = 1.0 / max(float(fps), 1.0)
    sh_mid = 0.5 * (k3[:, 16] + k3[:, 17])
    torso_len = np.maximum(np.linalg.norm(sh_mid - k3[:, 0], axis=1), 0.25)
    nom_torso = max(float(np.median(torso_len)), 0.25)

    rel_k = k3 - k3[:, 0:1, :]
    rel_spd = np.linalg.norm(np.gradient(rel_k, dt, axis=0), axis=2) if t_len >= 2 else np.zeros((t_len, 24))

    def _bone_ok(ia: int, ib: int, nom_ratio: float, sigma: float = 0.45) -> np.ndarray:
        bl = np.linalg.norm(k3[:, ib] - k3[:, ia], axis=1)
        ratio = bl / nom_torso
        err = np.abs(ratio - nom_ratio) / max(nom_ratio, 0.1)
        return np.exp(-((np.maximum(0.0, err - 0.30) / sigma) ** 2))

    def _spd_ok(idx: int, v_free: float = 4.2, v_sig: float = 2.2) -> np.ndarray:
        return np.exp(-((np.maximum(0.0, rel_spd[:, idx] - v_free) / v_sig) ** 2))

    def _leg_obs(ih: int, ik: int, ia: int) -> np.ndarray:
        g_th = _bone_ok(ih, ik, 0.84)
        g_sh = _bone_ok(ik, ia, 0.80)
        dz = k3[:, ih, 2] - k3[:, ia, 2]
        g_vert = 1.0 / (1.0 + np.exp(-np.clip(12.0 * (dz - leg_inversion_z_m), -15.0, 15.0)))
        g_spd = np.minimum(_spd_ok(ik, 4.2, 2.2), _spd_ok(ia, 4.8, 2.4))
        raw = np.clip(g_th * g_sh * g_vert * g_spd, 0.0, 1.0)
        if t_len >= 4:
            raw = gaussian_filter1d(raw, sigma=max(1.2, 0.06 * fps), mode="nearest")
        return np.clip(raw, 0.0, 1.0)

    def _arm_obs(is_: int, ie: int, iw: int) -> np.ndarray:
        g_u = _bone_ok(is_, ie, 0.56) * _spd_ok(ie, 5.5, 2.8)
        g_f = _bone_ok(ie, iw, 0.49) * _spd_ok(iw, 6.5, 3.2)
        raw = np.clip(np.sqrt(g_u * g_f), 0.0, 1.0)
        if t_len >= 4:
            raw = gaussian_filter1d(raw, sigma=max(1.0, 0.04 * fps), mode="nearest")
        return np.clip(raw, 0.0, 1.0)

    return {
        "l_leg": _leg_obs(1, 4, 7),
        "r_leg": _leg_obs(2, 5, 8),
        "l_arm": _arm_obs(16, 18, 20),
        "r_arm": _arm_obs(17, 19, 21),
    }


def purify_keypoints_empirical_bayes(
    k3: np.ndarray,
    fps: float,
    *,
    clean_noise_floor_m: float = 0.006,
    huber_min_thresh_m: float = 0.045,
    max_smooth_sigma_frames: float = 3.2,
    leg_obs_full_thresh: float = 0.85,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Purify SMPL-24 (T, 24, 3) keypoints via zero-phase Empirical-Bayes denoising & completion."""
    arr = np.asarray(k3, dtype=np.float64)
    t_len = int(arr.shape[0])
    if t_len < 7 or arr.shape[1] < 24:
        return arr.copy(), {
            "purify_noise_med_mm": 0.0,
            "purify_outlier_frac": 0.0,
            "purify_min_lower_obs": 1.0,
        }

    limb_obs = compute_offline_limb_observability(arr, fps)
    o_l_leg = limb_obs["l_leg"]
    o_r_leg = limb_obs["r_leg"]
    o_lower = 0.5 * (o_l_leg + o_r_leg)

    # 1. Robust Donoho MAD noise std estimate from 2nd differences (sqrt(6) norm of [-1, 2, -1])
    d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    sigma_est = np.median(np.abs(d2), axis=0) / (0.6745 * math.sqrt(6.0))  # (24, 3)

    # 2. 5-frame rolling median Huber despiking (immune to 1-2 frame teleports & L/R flips)
    pad = np.pad(arr, ((2, 2), (0, 0), (0, 0)), mode="edge")
    win = np.stack([pad[i : i + t_len] for i in range(5)], axis=0)  # (5, T, 24, 3)
    ref_med = np.median(win, axis=0)

    resid = arr - ref_med
    r_norm = np.linalg.norm(resid, axis=2)  # (T, 24)
    r_mad = np.maximum(np.median(r_norm, axis=0) * 1.4826, 0.015)
    thresh = np.maximum(4.0 * r_mad, huber_min_thresh_m)
    w_huber = np.where(r_norm <= thresh[None, :], 1.0, (thresh[None, :] / np.maximum(r_norm, 1e-6)) ** 2)
    k_despiked = w_huber[:, :, None] * arr + (1.0 - w_huber[:, :, None]) * ref_med
    outlier_frac = float(np.mean(w_huber < 0.99))

    # 3. Empirical-Bayes SNR-adaptive zero-phase Gaussian smoothing (axis-wise anisotropic)
    k_clean = k_despiked.copy()
    for j in range(24):
        for a in range(3):
            excess = max(0.0, float(sigma_est[j, a]) - clean_noise_floor_m)
            if excess > 1e-4:
                g_sig = min(max_smooth_sigma_frames, 2.8 * math.tanh(excess / 0.025))
                k_clean[:, j, a] = gaussian_filter1d(k_despiked[:, j, a], sigma=g_sig, mode="nearest")

    # 4. Continuous per-limb Bayesian completion for severely corrupted/missing lower limbs
    if float(np.min(o_lower)) < leg_obs_full_thresh:
        sh_mid = 0.5 * (k_clean[:, 16] + k_clean[:, 17])
        nom_torso = max(float(np.median(np.linalg.norm(sh_mid - k_clean[:, 0], axis=1))), 0.35)
        good_any = (o_l_leg > 0.75) | (o_r_leg > 0.75)
        if np.any(good_any):
            nom_leg_h = float(
                np.median(k_clean[good_any, 0, 2] - 0.5 * (k_clean[good_any, 7, 2] + k_clean[good_any, 8, 2]))
            )
        else:
            nom_leg_h = nom_torso * 1.65
        nom_leg_h = float(np.clip(nom_leg_h, 0.55, 1.05))

        hip_lat = k_clean[:, 1, :2] - k_clean[:, 2, :2]
        sh_lat = k_clean[:, 16, :2] - k_clean[:, 17, :2]
        lat = 0.5 * hip_lat + 0.5 * sh_lat
        lat_n = np.linalg.norm(lat, axis=1, keepdims=True)
        lat_u = np.where(lat_n > 1e-4, lat / np.maximum(lat_n, 1e-4), np.array([[0.0, 1.0]]))
        fwd_u = np.column_stack([lat_u[:, 1], -lat_u[:, 0]])

        half_w = 0.11
        for ik, ia, itoe, o_s, sign in (
            (4, 7, 10, o_l_leg, 1.0),
            (5, 8, 11, o_r_leg, -1.0),
        ):
            hip_nom = k_clean[:, 0].copy()
            hip_nom[:, :2] += (sign * half_w) * lat_u
            knee_nom = hip_nom.copy()
            knee_nom[:, :2] += 0.04 * fwd_u
            knee_nom[:, 2] -= 0.50 * nom_leg_h
            ank_nom = hip_nom.copy()
            ank_nom[:, 2] -= nom_leg_h
            toe_nom = ank_nom.copy()
            toe_nom[:, :2] += 0.14 * fwd_u
            toe_nom[:, 2] -= 0.04

            w_obs = np.clip(o_s / max(leg_obs_full_thresh, 1e-3), 0.0, 1.0)
            w = (w_obs ** 2)[:, None]
            k_clean[:, ik] = w * k_clean[:, ik] + (1.0 - w) * knee_nom
            k_clean[:, ia] = w * k_clean[:, ia] + (1.0 - w) * ank_nom
            k_clean[:, itoe] = w * k_clean[:, itoe] + (1.0 - w) * toe_nom

        # Dampen root XY drift continuously when both legs are severely unobserved
        pel_v = np.diff(k_clean[:, 0, :2], axis=0)
        w_xy = np.clip(0.5 * (o_lower[:-1] + o_lower[1:]) / 0.70, 0.0, 1.0)[:, None]
        pel_xy_new = np.vstack([k_clean[0:1, 0, :2], k_clean[0:1, 0, :2] + np.cumsum(pel_v * w_xy, axis=0)])
        shift_xy = pel_xy_new - k_clean[:, 0, :2]
        k_clean[:, :, :2] += shift_xy[:, None, :]

    stats = {
        "purify_noise_med_mm": float(np.median(sigma_est) * 1000.0),
        "purify_outlier_frac": outlier_frac,
        "purify_min_lower_obs": float(np.min(o_lower)),
    }
    return k_clean, stats
