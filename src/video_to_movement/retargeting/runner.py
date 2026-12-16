"""Orchestrator for HumanMotionData -> RobotTrajectoryData retargeting."""

from __future__ import annotations

from pathlib import Path

from video_to_movement.common import HumanMotionData, RobotTrajectoryData

from .config import load_retargeting_config, load_robot_spec
from .io import export_leju_gmr_csv, save_robot_trajectory
from .unified_solver import UnifiedKinodynamicRetargeter

DEFAULT_ROBOT_CONFIG = Path("config/robots/roban_s17/robot_roban_s17.yaml")
DEFAULT_RETARGET_CONFIG = Path("config/robots/roban_s17/retargeting_roban_s17.yaml")


def retarget_human_motion(
    motion: HumanMotionData,
    robot_config_path: str | Path = DEFAULT_ROBOT_CONFIG,
    retarget_config_path: str | Path = DEFAULT_RETARGET_CONFIG,
    output_dir: str | Path | None = None,
    export_csv: bool = True,
    *,
    artifacts: dict[str, Path] | None = None,
) -> RobotTrajectoryData:
    """Retarget human motion with the U2 unified spatio-temporal kinodynamic solver."""
    robot_spec = load_robot_spec(robot_config_path)
    cfg = load_retargeting_config(retarget_config_path)
    retargeter = UnifiedKinodynamicRetargeter(robot_spec=robot_spec, cfg=cfg)
    traj = retargeter.retarget(motion)

    if output_dir is not None:
        out_root = Path(output_dir)
        written = {"retargeted_pkl": save_robot_trajectory(traj, out_root / "retargeted.pkl")}
        if export_csv:
            written["retargeted_csv"] = export_leju_gmr_csv(traj, out_root / "retargeted.csv")
        if artifacts is not None:
            artifacts.update(written)

    return traj
