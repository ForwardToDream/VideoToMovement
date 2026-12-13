"""Configuration dataclasses and YAML loaders for robot control, RL tracking, and simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

from video_to_movement.common import load_robot_config


@dataclass(frozen=True)
class ExecutionQualityThresholds:
    """Quality thresholds evaluated after zero-fall physical RL execution."""

    max_dof_tracking_rmse_rad: float = 0.35
    max_upper_body_rmse_rad: float = 0.40
    max_rms_jerk_rad_s3: float = 350.0
    max_acc_power_above_6hz_ratio: float = 0.30
    max_foot_slip_per_step_m: float = 0.025
    max_torque_saturation_rate: float = 0.05
    max_self_collision_mm: float = 2.0
    max_joint_limit_violation_rate: float = 0.0
    max_vel_limit_violation_rate: float = 0.0
    max_acc_limit_violation_rate: float = 0.01
    max_root_pos_err_m: float = 0.50
    max_root_ori_err_deg: float = 25.0
    max_forearm_direction_err_deg: float = 25.0
    max_torso_up_err_deg: float = 15.0


@dataclass(frozen=True)
class RLTrackerConfig:
    """Formal RL whole-body tracking training & deployment parameters."""

    backend: str = "supermimic_gencoord"
    require_for_pipeline: bool = True
    policy_checkpoint: Path | None = None
    control_freq_hz: float = 50.0
    action_scale_mult: float = 0.55
    action_scale_min: float = 0.35
    action_scale_max: float = 0.60
    actor_obs: str = "proprio"
    history_length: int = 4
    horizon: int = 16
    iterations: int = 8001
    model_size: str = "medium"
    num_envs: int = 512
    solver_iters: int = 25
    solver_ls_iters: int = 40
    nconmax: int = 48
    njmax: int = 256
    anchor_body_name: str = "base_link"
    tracked_body_names: Tuple[str, ...] = ()
    foot_capsules: Tuple[Tuple[str, float], ...] = ()
    reward_terms: Dict[str, Dict[str, float]] = field(default_factory=dict)
    execution_quality: ExecutionQualityThresholds = field(
        default_factory=ExecutionQualityThresholds
    )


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
    fall_min_base_height_m: float
    fall_max_roll_pitch_rad: float
    rl_policy_checkpoint: Path | None = None
    rl_tracker: RLTrackerConfig = field(default_factory=RLTrackerConfig)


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
    rl_ckpt_raw = rl.get("policy_checkpoint")
    rl_ckpt = Path(rl_ckpt_raw) if rl_ckpt_raw else None
    foot_capsules = tuple(
        (str(item["fromto"]), float(item["radius"]))
        for item in (rl.get("foot_capsules") or ())
    )
    tracked_bodies = tuple(str(b) for b in (rl.get("tracked_body_names") or ()))
    reward_terms = {
        str(k): {str(pk): float(pv) for pk, pv in (v or {}).items()}
        for k, v in (rl.get("reward_terms") or {}).items()
    }
    eq = rl.get("execution_quality") or {}
    execution_quality = ExecutionQualityThresholds(
        max_dof_tracking_rmse_rad=float(eq.get("max_dof_tracking_rmse_rad", 0.35)),
        max_upper_body_rmse_rad=float(eq.get("max_upper_body_rmse_rad", 0.40)),
        max_rms_jerk_rad_s3=float(eq.get("max_rms_jerk_rad_s3", 350.0)),
        max_acc_power_above_6hz_ratio=float(eq.get("max_acc_power_above_6hz_ratio", 0.30)),
        max_foot_slip_per_step_m=float(eq.get("max_foot_slip_per_step_m", 0.025)),
        max_torque_saturation_rate=float(eq.get("max_torque_saturation_rate", 0.05)),
        max_self_collision_mm=float(eq.get("max_self_collision_mm", 2.0)),
        max_joint_limit_violation_rate=float(eq.get("max_joint_limit_violation_rate", 0.0)),
        max_vel_limit_violation_rate=float(eq.get("max_vel_limit_violation_rate", 0.0)),
        max_acc_limit_violation_rate=float(eq.get("max_acc_limit_violation_rate", 0.01)),
        max_root_pos_err_m=float(eq.get("max_root_pos_err_m", 0.50)),
        max_root_ori_err_deg=float(eq.get("max_root_ori_err_deg", 25.0)),
        max_forearm_direction_err_deg=float(eq.get("max_forearm_direction_err_deg", 25.0)),
        max_torso_up_err_deg=float(eq.get("max_torso_up_err_deg", 15.0)),
    )
    rl_tracker = RLTrackerConfig(
        backend=str(rl.get("backend", "supermimic_gencoord")),
        require_for_pipeline=bool(rl.get("require_for_pipeline", True)),
        policy_checkpoint=rl_ckpt,
        control_freq_hz=float(rl.get("control_freq_hz", 50.0)),
        action_scale_mult=float(rl.get("action_scale_mult", 0.55)),
        action_scale_min=float(rl.get("action_scale_min", 0.35)),
        action_scale_max=float(rl.get("action_scale_max", 0.60)),
        actor_obs=str(rl.get("actor_obs", "proprio")),
        history_length=int(rl.get("history_length", 4)),
        horizon=int(rl.get("horizon", 16)),
        iterations=int(rl.get("iterations", 8001)),
        model_size=str(rl.get("model_size", "medium")),
        num_envs=int(rl.get("num_envs", 512)),
        solver_iters=int(rl.get("solver_iters", 25)),
        solver_ls_iters=int(rl.get("solver_ls_iters", 40)),
        nconmax=int(rl.get("nconmax", 48)),
        njmax=int(rl.get("njmax", 256)),
        anchor_body_name=str(
            rl.get(
                "anchor_body_name",
                robot.pose_landmarks.torso if robot.pose_landmarks is not None else "base_link",
            )
        ),
        tracked_body_names=tracked_bodies,
        foot_capsules=foot_capsules,
        reward_terms=reward_terms,
        execution_quality=execution_quality,
    )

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
        fall_min_base_height_m=float(fall.get("min_base_height_m", 0.45)),
        fall_max_roll_pitch_rad=float(fall.get("max_roll_pitch_rad", 0.70)),
        rl_policy_checkpoint=rl_ckpt,
        rl_tracker=rl_tracker,
    )
