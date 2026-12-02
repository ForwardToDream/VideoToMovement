"""Quantitative metrics for smoothness, kinematic feasibility, tracking, and stability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from video_to_movement.common.schemas import RobotTrajectoryData


def compute_trajectory_metrics(
    traj: RobotTrajectoryData,
    pos_min: np.ndarray | None = None,
    pos_max: np.ndarray | None = None,
    vel_max: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute smoothness (jerk), speed/acc peaks, and joint limit violation rates."""
    dt = 1.0 / float(traj.fps)
    q = np.asarray(traj.dof_pos, dtype=np.float64)
    qd = (
        np.asarray(traj.dof_vel, dtype=np.float64)
        if traj.dof_vel is not None
        else np.gradient(q, dt, axis=0)
    )
    qdd = (
        np.asarray(traj.dof_acc, dtype=np.float64)
        if traj.dof_acc is not None
        else np.gradient(qd, dt, axis=0)
    )
    jerk = np.diff(q, n=3, axis=0) / (dt ** 3) if q.shape[0] > 4 else np.zeros((1, q.shape[1]))

    metrics: Dict[str, float] = {
        "num_frames": float(q.shape[0]),
        "fps": float(traj.fps),
        "mean_squared_jerk": float(np.mean(jerk ** 2)),
        "rms_jerk_rad_s3": float(np.sqrt(np.mean(jerk ** 2))),
        "peak_joint_vel_rad_s": float(np.max(np.abs(qd))),
        "peak_joint_acc_rad_s2": float(np.max(np.abs(qdd))),
        "joint_limit_violation_rate": 0.0,
        "vel_limit_violation_rate": 0.0,
    }
    if pos_min is not None and pos_max is not None:
        viol = (q < pos_min[None, :] - 1e-4) | (q > pos_max[None, :] + 1e-4)
        metrics["joint_limit_violation_rate"] = float(np.mean(viol))
    if vel_max is not None:
        v_viol = np.abs(qd) > vel_max[None, :] + 1e-3
        metrics["vel_limit_violation_rate"] = float(np.mean(v_viol))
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
) -> Dict[str, float]:
    """Compute trajectory tracking error, foot slip during stance, and CoM support distance."""
    dof_rmse = float(np.sqrt(np.mean((sim_dof_pos - ref_traj.dof_pos) ** 2)))
    root_rmse = float(np.sqrt(np.mean((sim_root_pos - ref_traj.root_pos) ** 2)))

    # Foot slip across frames marked as stance (or lowest 50% foot height fallback)
    slip_vals = []
    fc = ref_traj.foot_contact
    for idx, fpos in enumerate((foot_pos_l, foot_pos_r)):
        if fpos.shape[0] < 2:
            continue
        horiz_disp = np.linalg.norm(np.diff(fpos[:, :2], axis=0), axis=1)
        if fc is not None:
            stance = (fc[:-1, idx] > 0.5) & (fc[1:, idx] > 0.5)
            if np.any(stance):
                slip_vals.append(float(np.mean(horiz_disp[stance])))
        else:
            slip_vals.append(float(np.mean(horiz_disp)))
    mean_foot_slip_step_m = float(np.mean(slip_vals)) if slip_vals else 0.0

    # Horizontal distance from CoM projection to midpoint of planted feet
    support_mid = 0.5 * (foot_pos_l[:, :2] + foot_pos_r[:, :2])
    if fc is not None:
        only_l = (fc[:, 0] > 0.5) & (fc[:, 1] <= 0.5)
        only_r = (fc[:, 1] > 0.5) & (fc[:, 0] <= 0.5)
        support_mid[only_l] = foot_pos_l[only_l, :2]
        support_mid[only_r] = foot_pos_r[only_r, :2]
    com_dist = np.linalg.norm(sim_com_pos[:, :2] - support_mid, axis=1)

    return {
        "dof_tracking_rmse_rad": dof_rmse,
        "root_tracking_rmse_m": root_rmse,
        "mean_foot_slip_per_step_m": mean_foot_slip_step_m,
        "mean_com_to_support_dist_m": float(np.mean(com_dist)),
        "max_com_to_support_dist_m": float(np.max(com_dist)),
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
