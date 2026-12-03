"""Orchestrator and I/O helpers for trajectory optimization."""

from __future__ import annotations

from pathlib import Path

from video_to_movement.common import RobotTrajectoryData, load_trajectory_pkl, save_trajectory_pkl

from .config import load_robot_limits, load_trajectory_opt_config
from .optimizer import optimize_robot_trajectory

__all__ = ["load_trajectory_pkl", "optimize_trajectory", "save_trajectory_pkl"]

DEFAULT_ROBOT_CONFIG = Path("config/robots/roban_s17/robot_roban_s17.yaml")
DEFAULT_OPT_CONFIG = Path("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")


def optimize_trajectory(
    traj: RobotTrajectoryData,
    robot_config_path: str | Path = DEFAULT_ROBOT_CONFIG,
    opt_config_path: str | Path = DEFAULT_OPT_CONFIG,
    output_dir: str | Path | None = None,
    *,
    artifacts: dict[str, Path] | None = None,
) -> RobotTrajectoryData:
    """Optimize a retargeted RobotTrajectoryData and optionally save optimized.pkl."""
    limits = load_robot_limits(robot_config_path)
    cfg = load_trajectory_opt_config(opt_config_path)
    opt_traj = optimize_robot_trajectory(traj, limits=limits, cfg=cfg)

    if output_dir is not None:
        saved = save_trajectory_pkl(opt_traj, Path(output_dir) / "optimized.pkl")
        if artifacts is not None:
            artifacts["optimized_pkl"] = saved
    return opt_traj
