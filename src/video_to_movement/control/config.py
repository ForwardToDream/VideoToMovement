"""Configuration dataclasses and YAML loaders for robot control & simulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import yaml

from video_to_movement.common import load_robot_config


@dataclass
class ControlConfig:
    """Simulation, PD control, safety, RL tracker, and fall termination parameters."""

    robot: str
    mjcf_xml: Path
    sim_dt: float
    control_dt: float
    camera_distance: float
    kp_xml: np.ndarray
    kd_xml: np.ndarray
    pos_min_xml: np.ndarray
    pos_max_xml: np.ndarray
    torque_limits_xml: np.ndarray
    xml_to_actuator_indices: List[int]
    enable_torque_clip: bool
    enable_joint_soft_limit: bool
    soft_limit_margin_rad: float
    emergency_damping_kd: float
    fall_min_base_height_m: float
    fall_max_roll_pitch_rad: float
    default_standing_dof_pos_xml: np.ndarray | None = None
    rl_policy_checkpoint: Path | None = None
    rl_control_freq_hz: float = 50.0
    rl_action_scale: float = 0.25


def load_control_config(
    control_cfg_path: str | Path,
    robot_cfg_path: str | Path,
) -> ControlConfig:
    """Load ControlConfig from control_*.yaml and robot_*.yaml."""
    c_raw = (yaml.safe_load(Path(control_cfg_path).read_text(encoding="utf-8")) or {}).get(
        "control", {}
    )
    robot = load_robot_config(robot_cfg_path)

    sim = c_raw.get("simulation", {}) or {}
    pd = c_raw.get("pd_controller", {}) or {}
    gains_map = pd.get("gains_by_joint", {}) or {}
    rl = c_raw.get("rl_tracker", {}) or {}
    fall = rl.get("fall_termination", {}) or {}
    safety = c_raw.get("safety", {}) or {}

    robot_name = c_raw.get("robot", robot.name)
    mjcf_xml = sim.get("mjcf_xml", robot.mjcf_xml)
    if not robot.joints or robot_name is None or mjcf_xml is None or robot.xml_to_actuator_indices is None:
        raise ValueError(f"Control requires a robot name, MuJoCo model and joint mapping in {robot_cfg_path}")
    joints = robot.joints
    sim_dt = float(sim.get("sim_dt", 0.002))
    kp = np.array(
        [float(gains_map.get(j["name"], {}).get("kp", 60.0)) for j in joints],
        dtype=np.float64,
    )
    kd = np.array(
        [float(gains_map.get(j["name"], {}).get("kd", 2.0)) for j in joints],
        dtype=np.float64,
    )

    default_standing = (
        np.array(
            [float(robot.default_standing_dof_pos.get(j["name"], 0.0)) for j in joints],
            dtype=np.float64,
        )
        if robot.default_standing_dof_pos
        else None
    )
    rl_ckpt_raw = rl.get("policy_checkpoint")

    return ControlConfig(
        robot=str(robot_name),
        mjcf_xml=Path(mjcf_xml),
        sim_dt=sim_dt,
        control_dt=float(sim.get("control_dt", sim_dt)),
        camera_distance=float(sim.get("camera_distance", 2.0)),
        kp_xml=kp,
        kd_xml=kd,
        pos_min_xml=np.array([j["pos_limit_rad"][0] for j in joints], dtype=np.float64),
        pos_max_xml=np.array([j["pos_limit_rad"][1] for j in joints], dtype=np.float64),
        torque_limits_xml=np.array([j["torque_limit_nm"] for j in joints], dtype=np.float64),
        xml_to_actuator_indices=robot.xml_to_actuator_indices,
        enable_torque_clip=bool(safety.get("enable_torque_clip", True)),
        enable_joint_soft_limit=bool(safety.get("enable_joint_soft_limit", True)),
        soft_limit_margin_rad=float(safety.get("soft_limit_margin_rad", 0.02)),
        emergency_damping_kd=float(safety.get("emergency_damping_kd", 5.0)),
        fall_min_base_height_m=float(fall.get("min_base_height_m", 0.45)),
        fall_max_roll_pitch_rad=float(fall.get("max_roll_pitch_rad", 0.70)),
        default_standing_dof_pos_xml=default_standing,
        rl_policy_checkpoint=Path(rl_ckpt_raw) if rl_ckpt_raw else None,
        rl_control_freq_hz=float(rl.get("control_freq_hz", 50.0)),
        rl_action_scale=float(rl.get("action_scale", 0.25)),
    )
