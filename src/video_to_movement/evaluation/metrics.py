"""Quantitative metrics for smoothness, kinematic feasibility, tracking, and stability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from video_to_movement.common import HumanMotionData, RobotTrajectoryData


def _highfreq_rms_mm(pos_1d_m: np.ndarray, fps: float, cutoff_hz: float = 2.0) -> float:
    """Compute RMS amplitude (mm) of components strictly above cutoff_hz."""
    n = pos_1d_m.shape[0]
    if n < 8:
        return 0.0
    sig = np.asarray(pos_1d_m, dtype=np.float64) - float(np.mean(pos_1d_m))
    freqs = np.fft.rfftfreq(n, d=1.0 / max(float(fps), 1e-3))
    spec = np.fft.rfft(sig)
    spec[freqs <= cutoff_hz] = 0.0
    hf = np.fft.irfft(spec, n=n)
    return float(np.std(hf) * 1000.0)


def _acc_power_above_hz_ratio(acc: np.ndarray, fps: float, cutoff_hz: float) -> float:
    """Fraction of total acceleration spectral power residing above cutoff_hz."""
    n = acc.shape[0]
    if n < 8:
        return 0.0
    freqs = np.fft.rfftfreq(n, d=1.0 / max(float(fps), 1e-3))
    spec = np.abs(np.fft.rfft(acc, axis=0)) ** 2
    tot = float(np.sum(spec))
    if tot <= 1e-12:
        return 0.0
    return float(np.sum(spec[freqs > cutoff_hz]) / tot)


def compute_vision_metrics(motion: HumanMotionData) -> Dict[str, float]:
    """Compute high-frequency shake & spectral jitter diagnostics on Z-up HumanMotionData."""
    fps = float(motion.fps)
    dt = 1.0 / max(fps, 1e-3)
    if motion.keypoints_3d is not None and motion.keypoints_3d.shape[0] >= 4:
        pts = np.asarray(motion.keypoints_3d, dtype=np.float64)
        pelvis = pts[:, 0, :]
        acc = np.diff(pts, n=2, axis=0) / (dt ** 2)
        jerk = np.diff(pts, n=3, axis=0) / (dt ** 3)
    else:
        pelvis = np.asarray(motion.root_transl, dtype=np.float64)
        acc = np.diff(pelvis, n=2, axis=0) / (dt ** 2) if pelvis.shape[0] >= 3 else np.zeros((1, 3))
        jerk = np.diff(pelvis, n=3, axis=0) / (dt ** 3) if pelvis.shape[0] >= 4 else np.zeros((1, 3))

    return {
        "num_frames": float(pelvis.shape[0]),
        "fps": fps,
        "human_rms_jerk_m_s3": float(np.sqrt(np.mean(jerk ** 2))),
        "pelvis_hf_shake_x_mm": _highfreq_rms_mm(pelvis[:, 0], fps, cutoff_hz=2.0),
        "pelvis_hf_shake_y_mm": _highfreq_rms_mm(pelvis[:, 1], fps, cutoff_hz=2.0),
        "pelvis_hf_shake_z_mm": _highfreq_rms_mm(pelvis[:, 2], fps, cutoff_hz=2.0),
        "human_acc_power_above_4hz_ratio": _acc_power_above_hz_ratio(acc, fps, cutoff_hz=4.0),
    }


def compute_trajectory_metrics(
    traj: RobotTrajectoryData,
    pos_min: np.ndarray | None = None,
    pos_max: np.ndarray | None = None,
    vel_max: np.ndarray | None = None,
    acc_max: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute smoothness (jerk), speed/acc peaks, high-freq power, and limit violations."""
    dt = 1.0 / float(traj.fps)
    q = np.asarray(traj.dof_pos, dtype=np.float64)
    rp = np.asarray(traj.root_pos, dtype=np.float64)
    if traj.dof_vel is not None:
        qd = np.asarray(traj.dof_vel, dtype=np.float64)
    elif q.shape[0] >= 2:
        qd = np.gradient(q, dt, axis=0)
    else:
        qd = np.zeros_like(q)
    if traj.dof_acc is not None:
        qdd = np.asarray(traj.dof_acc, dtype=np.float64)
    elif qd.shape[0] >= 2:
        qdd = np.gradient(qd, dt, axis=0)
    else:
        qdd = np.zeros_like(qd)
    jerk = np.diff(q, n=3, axis=0) / (dt ** 3) if q.shape[0] >= 4 else np.zeros((1, q.shape[1]))

    metrics: Dict[str, float] = {
        "num_frames": float(q.shape[0]),
        "fps": float(traj.fps),
        "mean_squared_jerk": float(np.mean(jerk ** 2)),
        "rms_jerk_rad_s3": float(np.sqrt(np.mean(jerk ** 2))),
        "peak_joint_vel_rad_s": float(np.max(np.abs(qd))),
        "peak_joint_acc_rad_s2": float(np.max(np.abs(qdd))),
        "acc_power_above_6hz_ratio": _acc_power_above_hz_ratio(qdd, float(traj.fps), cutoff_hz=6.0),
        "root_hf_shake_x_mm": _highfreq_rms_mm(rp[:, 0], float(traj.fps), cutoff_hz=2.0),
        "joint_limit_violation_rate": 0.0,
        "vel_limit_violation_rate": 0.0,
        "acc_limit_violation_rate": 0.0,
    }
    if pos_min is not None and pos_max is not None:
        viol = (q < pos_min[None, :] - 1e-4) | (q > pos_max[None, :] + 1e-4)
        metrics["joint_limit_violation_rate"] = float(np.mean(viol))
    if vel_max is not None:
        v_viol = np.abs(qd) > vel_max[None, :] + 1e-3
        metrics["vel_limit_violation_rate"] = float(np.mean(v_viol))
    if acc_max is not None:
        a_viol = np.abs(qdd) > acc_max[None, :] + 1e-2
        metrics["acc_limit_violation_rate"] = float(np.mean(a_viol))
    return metrics


def compute_tracking_and_stability_metrics(
    ref_traj: RobotTrajectoryData,
    sim_root_pos: np.ndarray,
    sim_dof_pos: np.ndarray,
    sim_com_pos: np.ndarray,
    foot_pos_l: np.ndarray,
    foot_pos_r: np.ndarray,
    torque_saturation_rate: float,
    survived_steps: int,
    total_steps: int,
) -> dict[str, float | int | None]:
    """Compute tracking and support metrics over survived frames using reference contacts."""
    n_total = min(len(ref_traj.dof_pos), len(sim_dof_pos), len(sim_root_pos))
    n_ok = min(max(int(survived_steps), 0), n_total)
    if n_ok > 0:
        dof_rmse: float | None = float(
            np.sqrt(np.mean((sim_dof_pos[:n_ok] - ref_traj.dof_pos[:n_ok]) ** 2))
        )
        root_rmse: float | None = float(
            np.sqrt(np.mean((sim_root_pos[:n_ok] - ref_traj.root_pos[:n_ok]) ** 2))
        )
    else:
        dof_rmse = None
        root_rmse = None

    mean_slip: float | None = None
    stance_transitions = 0
    com_dist = np.empty(0)
    if ref_traj.foot_contact is not None and n_ok > 0:
        contact_full = np.asarray(ref_traj.foot_contact)
        if contact_full.shape != (len(foot_pos_l), 2):
            raise ValueError(
                f"foot_contact must have shape {(len(foot_pos_l), 2)}, got {contact_full.shape}"
            )
        contact = contact_full[:n_ok]
        feet = np.stack((foot_pos_l[:n_ok, :2], foot_pos_r[:n_ok, :2]), axis=1)
        stance = np.isfinite(contact) & (contact > 0.5) & np.all(np.isfinite(feet), axis=2)

        if n_ok >= 2:
            transitions = stance[:-1] & stance[1:]
            displacement = np.linalg.norm(np.diff(feet, axis=0), axis=2)
            slip_values = displacement[transitions]
            stance_transitions = int(slip_values.size)
            if stance_transitions > 0:
                mean_slip = float(np.mean(slip_values))

        com_xy = sim_com_pos[:n_ok, :2]
        supported = np.any(stance, axis=1) & np.all(np.isfinite(com_xy), axis=1)
        labelled_feet = stance[supported]
        planted = np.where(labelled_feet[:, :, None], feet[supported], 0.0)
        support_mid = planted.sum(axis=1) / labelled_feet.sum(axis=1, keepdims=True)
        com_dist = np.linalg.norm(com_xy[supported] - support_mid, axis=1)

    return {
        "dof_tracking_rmse_rad": dof_rmse,
        "root_tracking_rmse_m": root_rmse,
        "mean_foot_slip_per_step_m": mean_slip,
        "stance_transition_count": stance_transitions,
        "mean_com_to_support_dist_m": float(np.mean(com_dist)) if com_dist.size else None,
        "max_com_to_support_dist_m": float(np.max(com_dist)) if com_dist.size else None,
        "support_frame_count": int(com_dist.size),
        "torque_saturation_rate": float(torque_saturation_rate),
        "survived_steps": float(survived_steps),
        "total_steps": float(total_steps),
        "episode_survival_ratio": float(survived_steps / max(total_steps, 1)),
    }


def save_evaluation_report(report: Dict[str, Any], path: str | Path) -> Path:
    """Persist structured evaluation metrics report as JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path
