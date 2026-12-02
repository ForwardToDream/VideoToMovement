"""Orchestrator and I/O helpers for trajectory optimization."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from video_to_movement.common.schemas import RobotTrajectoryData

from .config import load_robot_limits, load_trajectory_opt_config
from .optimizer import optimize_robot_trajectory

DEFAULT_ROBOT_CONFIG = Path("config/robots/roban_s17/robot_roban_s17.yaml")
DEFAULT_OPT_CONFIG = Path("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")


def load_trajectory_pkl(path: str | Path) -> RobotTrajectoryData:
    with Path(path).open("rb") as f:
        d = pickle.load(f)
    return RobotTrajectoryData(
        robot_name=str(d.get("robot", "roban_s17")),
        fps=float(d["fps"]),
        root_pos=np.asarray(d["root_pos"], dtype=np.float64),
        root_rot=np.asarray(d["root_rot"], dtype=np.float64),
        dof_pos=np.asarray(d["dof_pos"], dtype=np.float64),
        joint_names=list(d.get("joint_names", [])),
        quat_order=str(d.get("quat_order", "xyzw")),
        foot_contact=np.asarray(d["foot_contact"], dtype=np.float32) if d.get("foot_contact") is not None else None,
        com_pos=np.asarray(d["com_pos"], dtype=np.float64) if d.get("com_pos") is not None else None,
        metadata=dict(d.get("metadata", {})),
    )


def save_trajectory_pkl(traj: RobotTrajectoryData, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fps": float(traj.fps),
        "robot": traj.robot_name,
        "quat_order": traj.quat_order,
        "root_pos": traj.root_pos,
        "root_rot": traj.root_rot,
        "dof_pos": traj.dof_pos,
        "dof_vel": traj.dof_vel,
        "dof_acc": traj.dof_acc,
        "joint_names": traj.joint_names,
        "foot_contact": traj.foot_contact,
        "com_pos": traj.com_pos,
        "metadata": traj.metadata,
    }
    with out.open("wb") as f:
        pickle.dump(payload, f)
    return out


def optimize_trajectory(
    traj: RobotTrajectoryData,
    robot_config_path: str | Path = DEFAULT_ROBOT_CONFIG,
    opt_config_path: str | Path = DEFAULT_OPT_CONFIG,
    output_dir: str | Path | None = None,
) -> RobotTrajectoryData:
    """Optimize a retargeted RobotTrajectoryData and optionally save optimized.pkl."""
    limits = load_robot_limits(robot_config_path)
    cfg = load_trajectory_opt_config(opt_config_path)
    opt_traj = optimize_robot_trajectory(traj, limits=limits, cfg=cfg)

    if output_dir is not None:
        save_trajectory_pkl(opt_traj, Path(output_dir) / "optimized.pkl")
    return opt_traj
