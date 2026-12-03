"""Foot contact estimation from Z-up human motion."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .config import FootContactConfig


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
