"""Resampling and non-destructive kinodynamic feasibility auditing for U2 trajectories."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from video_to_movement.common import (
    RobotTrajectoryData,
    align_quat_hemisphere,
    quat_wxyz_to_xyzw,
    require_joint_order,
)

from .config import RobotLimits, TrajectoryOptConfig
from .constraints import audit_physical_constraints, summarize_physical_feasibility


def resample_trajectory(
    traj: RobotTrajectoryData,
    target_fps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Resample root_pos, root_rot (xyzw), dof_pos, foot_contact, com_pos to target_fps."""
    t_in_len = traj.root_pos.shape[0]
    if t_in_len == 0:
        raise ValueError("Cannot resample an empty trajectory")
    t_in = np.arange(t_in_len, dtype=np.float64) / float(traj.fps)
    q_in = traj.root_rot.astype(np.float64, copy=True)
    if traj.quat_order == "wxyz":
        q_in = quat_wxyz_to_xyzw(q_in)
    elif traj.quat_order != "xyzw":
        raise ValueError(f"Unsupported quat_order={traj.quat_order!r}")
    q_in = align_quat_hemisphere(q_in)
    if t_in_len < 2 or abs(traj.fps - target_fps) < 1e-6:
        return (
            traj.root_pos.astype(np.float64).copy(),
            q_in,
            traj.dof_pos.astype(np.float64).copy(),
            traj.foot_contact.copy() if traj.foot_contact is not None else None,
            traj.com_pos.astype(np.float64).copy() if traj.com_pos is not None else None,
            t_in,
        )

    duration = t_in[-1]
    n_out = max(2, int(round(duration * target_fps)) + 1)
    t_out = np.linspace(0.0, duration, n_out, dtype=np.float64)

    root_pos = CubicSpline(t_in, traj.root_pos.astype(np.float64), axis=0)(t_out)
    dof_pos = CubicSpline(t_in, traj.dof_pos.astype(np.float64), axis=0)(t_out)
    root_rot = align_quat_hemisphere(Slerp(t_in, R.from_quat(q_in))(t_out).as_quat())

    fc_out = None
    if traj.foot_contact is not None:
        idx_nn = np.clip(np.rint(t_out * traj.fps).astype(int), 0, t_in_len - 1)
        fc_out = traj.foot_contact[idx_nn].copy()

    com_out = None
    if traj.com_pos is not None:
        com_out = CubicSpline(t_in, traj.com_pos.astype(np.float64), axis=0)(t_out)

    return root_pos, root_rot, dof_pos, fc_out, com_out, t_out


def optimize_robot_trajectory(
    traj: RobotTrajectoryData,
    limits: RobotLimits,
    cfg: TrajectoryOptConfig,
) -> RobotTrajectoryData:
    """Resample to target fps, compute derivatives & FK CoM, and audit physical constraints."""
    require_joint_order(traj, limits.joint_names)
    root_opt, root_rot_opt, dof_opt, fc_r, com_r, t = resample_trajectory(
        traj, target_fps=cfg.output_fps
    )
    t_len = t.shape[0]
    dt = 1.0 / cfg.output_fps
    joint_names = traj.joint_names or limits.joint_names

    if t_len == 1:
        dof_vel = np.zeros_like(dof_opt)
        dof_acc = np.zeros_like(dof_opt)
    else:
        dof_vel = np.gradient(dof_opt, dt, axis=0)
        dof_acc = np.gradient(dof_vel, dt, axis=0)

    raw_clr = (traj.metadata or {}).get("target_ground_clearance_m")
    target_clr_out: np.ndarray | None = None
    if raw_clr is not None and len(raw_clr) == traj.root_pos.shape[0] and len(raw_clr) > 0:
        t_in_clr = np.arange(len(raw_clr), dtype=np.float64) / float(traj.fps)
        target_clr_out = np.maximum(
            0.0, np.interp(t, t_in_clr, np.asarray(raw_clr, dtype=np.float64))
        )

    constraint_audit, com_fk = audit_physical_constraints(
        root_pos=root_opt,
        root_rot_xyzw=root_rot_opt,
        dof_pos=dof_opt,
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        fps=cfg.output_fps,
        limits=limits,
        cfg=cfg,
        target_clearance_m=target_clr_out,
        return_com=True,
    )

    jerk = np.diff(dof_opt, n=3, axis=0) / (dt ** 3) if t_len > 4 else np.zeros((1, dof_opt.shape[1]))
    msj = float(np.mean(jerk ** 2))

    out_meta = {
        **traj.metadata,
        "trajectory_opt": {
            "method": "kinodynamic_audit",
            "output_fps": float(cfg.output_fps),
            "optimized_msj": msj,
            "pose_rmse_rad": 0.0,
        },
        "physical_constraints": constraint_audit,
        "physical_feasibility": summarize_physical_feasibility(constraint_audit, cfg),
    }
    if target_clr_out is not None:
        out_meta["target_ground_clearance_m"] = target_clr_out.tolist()

    return RobotTrajectoryData(
        robot_name=traj.robot_name,
        fps=float(cfg.output_fps),
        root_pos=root_opt,
        root_rot=root_rot_opt,
        dof_pos=dof_opt,
        joint_names=list(joint_names),
        quat_order="xyzw",
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        foot_contact=fc_r,
        com_pos=com_fk if com_fk is not None else com_r,
        metadata=out_meta,
    )
