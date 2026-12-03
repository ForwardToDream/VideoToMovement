"""Trajectory format aliases and Leju-GMR CSV export."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from video_to_movement.common import (
    RobotTrajectoryData,
    load_robot_trajectory,
    save_robot_trajectory,
    validate_robot_trajectory,
)

__all__ = [
    "export_leju_gmr_csv", "load_robot_trajectory", "save_robot_trajectory",
    "validate_robot_trajectory",
]


def export_leju_gmr_csv(traj: RobotTrajectoryData, path: str | Path) -> Path:
    """Export RobotTrajectoryData to headerless CSV [root_pos(3), root_rot_xyzw(4), dof_pos(N)]."""
    validate_robot_trajectory(traj)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rr = traj.root_rot
    if traj.quat_order == "wxyz":
        rr = rr[:, [1, 2, 3, 0]]
    rows = np.concatenate([traj.root_pos, rr, traj.dof_pos], axis=1)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in rows:
            writer.writerow(row.tolist())
    return out_path
