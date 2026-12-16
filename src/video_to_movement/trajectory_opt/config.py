"""Configuration dataclasses and YAML loaders for trajectory auditing and limits."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np
import yaml

from video_to_movement.common import load_robot_config


@dataclass
class RobotLimits:
    """Joint names and kinematic/dynamic limits in XML joint order."""

    joint_names: List[str]
    pos_min: np.ndarray
    pos_max: np.ndarray
    vel_max: np.ndarray
    acc_max: np.ndarray
    torque_max: np.ndarray
    groups: List[str]
    mjcf_xml: Path | None = None
    foot_l_bodies: Tuple[str, ...] = ()
    foot_r_bodies: Tuple[str, ...] = ()


@dataclass
class TrajectoryOptConfig:
    """Settings parsed from config/robots/*/trajectory_opt_*.yaml."""

    robot: str = ""
    output_fps: float = 50.0
    joint_limit_margin_rad: float = 0.02
    enforce_velocity_limits: bool = True
    enforce_acceleration_limits: bool = True
    min_knee_angle_rad: float = 0.08
    knee_joints: List[str] = field(default_factory=list)
    ground_height_m: float = 0.0


def load_robot_limits(robot_cfg_path: str | Path) -> RobotLimits:
    """Load joint limits in XML order from robot_*.yaml."""
    robot = load_robot_config(robot_cfg_path)
    joints = robot.joints
    if not joints:
        raise ValueError(f"Robot joint limits are missing in {robot_cfg_path}")
    landmarks = robot.pose_landmarks
    foot_l_bodies: Tuple[str, ...] = (
        (landmarks.ankles[0], landmarks.toes[0]) if landmarks is not None else ()
    )
    foot_r_bodies: Tuple[str, ...] = (
        (landmarks.ankles[1], landmarks.toes[1]) if landmarks is not None else ()
    )
    return RobotLimits(
        joint_names=[j["name"] for j in joints],
        pos_min=np.array([j["pos_limit_rad"][0] for j in joints], dtype=np.float64),
        pos_max=np.array([j["pos_limit_rad"][1] for j in joints], dtype=np.float64),
        vel_max=np.array([j["vel_limit_rad_s"] for j in joints], dtype=np.float64),
        acc_max=np.array([j["acc_limit_rad_s2"] for j in joints], dtype=np.float64),
        torque_max=np.array([j["torque_limit_nm"] for j in joints], dtype=np.float64),
        groups=[j["group"] for j in joints],
        mjcf_xml=robot.mjcf_xml,
        foot_l_bodies=foot_l_bodies,
        foot_r_bodies=foot_r_bodies,
    )


def load_trajectory_opt_config(opt_cfg_path: str | Path) -> TrajectoryOptConfig:
    """Load TrajectoryOptConfig from trajectory_opt_*.yaml."""
    raw = yaml.safe_load(Path(opt_cfg_path).read_text(encoding="utf-8")) or {}
    to = raw.get("trajectory_opt", raw)
    co = to.get("constraints", {}) or {}
    return TrajectoryOptConfig(
        robot=str(to.get("robot", "")),
        output_fps=float(to.get("output_fps", 50.0)),
        joint_limit_margin_rad=float(co.get("joint_limit_margin_rad", 0.02)),
        enforce_velocity_limits=bool(co.get("enforce_velocity_limits", True)),
        enforce_acceleration_limits=bool(co.get("enforce_acceleration_limits", True)),
        min_knee_angle_rad=float(co.get("min_knee_angle_rad", 0.08)),
        knee_joints=[str(x) for x in (co.get("knee_joints") or ())],
        ground_height_m=float(co.get("ground_height_m", 0.0)),
    )
