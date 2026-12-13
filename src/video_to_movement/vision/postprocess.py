"""Foot contact estimation and monocular depth/root stabilization for Z-up human motion."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import butter, savgol_filter, sosfiltfilt

from video_to_movement.common import (
    compute_local_floor_baseline,
    estimate_smpl24_flight_clearance,
    fit_floor_plane_heights,
)

from .config import FootContactConfig, PostprocessConfig


def _zero_phase_lowpass(
    arr: np.ndarray,
    fps: float,
    cutoff_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass filtering along axis 0 with short-clip fallback."""
    t_len = arr.shape[0]
    nyq = 0.5 * float(fps)
    if t_len < 15 or nyq <= 0.0 or cutoff_hz <= 0.0 or cutoff_hz >= 0.9 * nyq:
        return arr.astype(np.float64, copy=True)
    sos = butter(order, cutoff_hz / nyq, btype="low", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), t_len - 1)
    return sosfiltfilt(sos, arr.astype(np.float64), axis=0, padlen=padlen)


def _compute_side_contact(
    foot_pts: np.ndarray,
    fps: float,
    cfg: FootContactConfig,
    min_z_rel_override: np.ndarray | None = None,
) -> np.ndarray:
    """Compute binary contact vector (T,) from one foot's Z-up 3D landmarks (T, F, 3)."""
    t_len = foot_pts.shape[0]
    dt = 1.0 / max(fps, 1e-3)
    if min_z_rel_override is not None:
        min_z_rel = np.asarray(min_z_rel_override, dtype=np.float64)
    else:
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

    foot_heights_4, min_fz = fit_floor_plane_heights(smpl24_zup)
    local_base = compute_local_floor_baseline(min_fz, fps)
    l_rel = np.maximum(0.0, np.min(foot_heights_4[:, [0, 2]], axis=1) - local_base)
    r_rel = np.maximum(0.0, np.min(foot_heights_4[:, [1, 3]], axis=1) - local_base)

    contacts = np.zeros((t_len, 2), dtype=np.float32)
    # SMPL-24 left ankle/foot = (7, 10), right ankle/foot = (8, 11)
    for col, (idxs, rel_h) in enumerate((([7, 10], l_rel), ([8, 11], r_rel))):
        contacts[:, col] = _compute_side_contact(
            smpl24_zup[:, idxs, :], fps, cfg, min_z_rel_override=rel_h
        )

    _, is_air, _ = estimate_smpl24_flight_clearance(smpl24_zup, fps)
    contacts[is_air] = 0.0
    return contacts


def _align_xy_and_ground(pts: np.ndarray, post_cfg: PostprocessConfig) -> np.ndarray:
    out = pts.astype(np.float32, copy=True)
    if out.shape[0] == 0:
        return out
    if post_cfg.center_initial_xy:
        xy0 = out[0, 0, :2].copy()
        out[:, :, :2] -= xy0[None, None, :]
    if post_cfg.align_ground_z:
        foot_z = out[:, [7, 8, 10, 11], 2]
        ground_z = float(np.percentile(np.min(foot_z, axis=1), 5.0))
        out[:, :, 2] -= ground_z
    return out


def stabilize_smpl24_zup(
    smpl24_zup: np.ndarray,
    fps: float,
    post_cfg: PostprocessConfig,
    fc_cfg: FootContactConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Suppress monocular depth breathing and anchor pelvis XY during foot stance.

    Returns (stabilized_smpl24_zup, foot_contact, root_transl).
    """
    fc_cfg = fc_cfg or FootContactConfig()
    pts_in = np.asarray(smpl24_zup, dtype=np.float32)
    t_len = pts_in.shape[0]
    if t_len < 4 or not post_cfg.stabilize_enabled:
        out = _align_xy_and_ground(pts_in, post_cfg)
        fc = estimate_smpl24_foot_contact(out, fps=fps, cfg=fc_cfg)
        return out, fc, out[:, 0, :].copy()

    root_raw = pts_in[:, 0, :].astype(np.float64)
    local_raw = pts_in.astype(np.float64) - root_raw[:, None, :]

    # Preserve crisp dance dynamics in local pose while removing >4.5 Hz regression noise
    local_clean = _zero_phase_lowpass(local_raw, fps=fps, cutoff_hz=post_cfg.local_pose_cutoff_hz)
    local_clean[:, 0, :] = 0.0

    # Separately attenuate noisy monocular depth axis X vs lateral Y and vertical Z
    root_lp = root_raw.copy()
    root_lp[:, 0] = _zero_phase_lowpass(root_raw[:, 0], fps=fps, cutoff_hz=post_cfg.depth_cutoff_hz)
    root_lp[:, 1:] = _zero_phase_lowpass(root_raw[:, 1:], fps=fps, cutoff_hz=post_cfg.lateral_cutoff_hz)

    prelim = (root_lp[:, None, :] + local_clean).astype(np.float32)
    fc = estimate_smpl24_foot_contact(prelim, fps=fps, cfg=fc_cfg)

    strength = float(np.clip(post_cfg.contact_anchor_strength, 0.0, 1.0))
    root_work = root_lp.copy()
    if strength > 0.0:
        l_mid_local = np.mean(local_clean[:, [7, 10], :2], axis=1)
        r_mid_local = np.mean(local_clean[:, [8, 11], :2], axis=1)
        for t in range(1, t_len):
            delta_lp = root_lp[t, :2] - root_lp[t - 1, :2]
            l_stance = fc[t - 1, 0] > 0.5 and fc[t, 0] > 0.5
            r_stance = fc[t - 1, 1] > 0.5 and fc[t, 1] > 0.5
            if l_stance or r_stance:
                foot_deltas = []
                if l_stance:
                    foot_deltas.append(l_mid_local[t] - l_mid_local[t - 1])
                if r_stance:
                    foot_deltas.append(r_mid_local[t] - r_mid_local[t - 1])
                d_local_xy = np.mean(foot_deltas, axis=0)
                target_delta = (1.0 - strength) * delta_lp + strength * (-d_local_xy)
                pred_xy = root_work[t - 1, :2] + target_delta
                root_work[t, :2] = 0.92 * pred_xy + 0.08 * root_lp[t, :2]
            else:
                pred_xy = root_work[t - 1, :2] + delta_lp
                root_work[t, :2] = 0.85 * pred_xy + 0.15 * root_lp[t, :2]

    # Only re-filter anchored XY; vertical Z was already filtered once in root_lp.
    root_clean = root_work.copy()
    root_clean[:, 0] = _zero_phase_lowpass(root_work[:, 0], fps=fps, cutoff_hz=post_cfg.depth_cutoff_hz)
    root_clean[:, 1] = _zero_phase_lowpass(root_work[:, 1], fps=fps, cutoff_hz=post_cfg.lateral_cutoff_hz)

    out = _align_xy_and_ground((root_clean[:, None, :] + local_clean).astype(np.float32), post_cfg)

    final_fc = estimate_smpl24_foot_contact(out, fps=fps, cfg=fc_cfg)
    root_transl = out[:, 0, :].astype(np.float32).copy()
    return out, final_fc, root_transl
