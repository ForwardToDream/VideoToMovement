"""Configuration dataclasses and YAML loaders for robot control, SONIC tracking, and simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

from video_to_movement.common import KinodynamicGeometry, load_robot_config


@dataclass(frozen=True)
class SonicStandingRampConfig:
    """Standing ramp-in / ramp-out parameters for real-robot SONIC CSV export."""

    enabled: bool = True
    ramp_s: float = 0.8
    hold_stand_s: float = 0.3
    sole_clearance_m: float = 0.003


@dataclass(frozen=True)
class SonicILCConfig:
    """Closed-loop contact-aware physical-compliance Iterative Learning Control (ILC) settings."""

    enabled: bool = False
    max_evals: int = 6
    arm_gain: float = 0.35
    waist_gain: float = 0.0
    leg_compliance_alphas: Tuple[float, ...] = (0.25, 0.45)
    leg_smooth_sigma_s: float = 0.05
    root_xy_smooth_sigma_s: float = 0.06
    arm_smooth_sigma_s: float = 0.04
    joint_cap_rad: float = 0.25
    w_chatter: float = 1.0
    w_slip_mm: float = 35.0
    w_td_slip_p95_mm: float = 10.0
    w_dof_rmse: float = 300.0


@dataclass(frozen=True)
class SonicTrackerConfig:
    """Robot-specific OpenLET SONIC 5-input ONNX deployment contract (loaded from YAML)."""

    policy_joint_order: Tuple[str, ...] = ()
    joint_direction_by_joint: Dict[str, float] = field(default_factory=dict)
    joint_default_pos_by_joint: Dict[str, float] = field(default_factory=dict)
    action_scale: float = 0.5
    history_length: int = 10
    future_steps: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    boot_max: float = 12.0
    fixed_reference_yaw: bool = True
    imu_site: str = "imu"
    torso_body: str = "torso"
    waist_joint: str | None = None
    head_pd_kp: float = 15.0
    head_pd_kd: float = 1.5
    head_torque_limit_nm: float = 12.0
    standing_ramps: SonicStandingRampConfig = field(default_factory=SonicStandingRampConfig)
    ilc: SonicILCConfig = field(default_factory=SonicILCConfig)
    csv_export_enabled: bool = True
    csv_export_delimiter: str = ","


@dataclass(frozen=True)
class ExecutionQualityThresholds:
    """Quality thresholds evaluated after zero-fall physical RL execution."""

    max_dof_tracking_rmse_rad: float = 0.35
    max_upper_body_rmse_rad: float = 0.40
    max_rms_jerk_rad_s3: float = 350.0
    max_acc_power_above_6hz_ratio: float = 0.30
    max_foot_slip_per_step_m: float = 0.002
    max_touchdown_slip_p95_m: float = 0.005
    max_contact_chatter_per_min: float = 30.0
    max_torque_saturation_rate: float = 0.05
    max_self_collision_mm: float = 2.0
    max_joint_limit_violation_rate: float = 0.0
    max_vel_limit_violation_rate: float = 0.0
    max_acc_limit_violation_rate: float = 0.01
    max_root_pos_err_m: float = 0.50
    max_root_ori_err_deg: float = 25.0
    max_forearm_direction_err_deg: float = 20.0
    max_torso_up_err_deg: float = 18.0
    max_human_xy_rmse_m: float = 0.30
    min_root_xy_range_ratio: float = 0.75
    max_root_xy_range_ratio: float = 1.25
    min_root_xy_vel_corr: float = 0.45


@dataclass(frozen=True)
class RLTrackerConfig:
    """Formal whole-body physical tracking controller settings."""

    require_for_pipeline: bool = True
    policy_checkpoint: Path | None = None
    control_freq_hz: float = 50.0
    sonic: SonicTrackerConfig = field(default_factory=SonicTrackerConfig)
    execution_quality: ExecutionQualityThresholds = field(
        default_factory=ExecutionQualityThresholds
    )


@dataclass
class ControlConfig:
    """Simulation, PD control, safety, SONIC tracker, and fall termination parameters."""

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
    joint_names_xml: Tuple[str, ...] = ()
    default_standing_dof_pos_xml: Dict[str, float] = field(default_factory=dict)
    kinodynamic_geometry: KinodynamicGeometry | None = None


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
        raise ValueError(
            f"Control requires a robot name, MuJoCo model and joint mapping in {robot_cfg_path}"
        )
    joints = robot.joints
    sim_dt = float(sim.get("sim_dt", 0.001))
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

    eq = rl.get("execution_quality") or {}
    execution_quality = ExecutionQualityThresholds(
        max_dof_tracking_rmse_rad=float(eq.get("max_dof_tracking_rmse_rad", 0.35)),
        max_upper_body_rmse_rad=float(eq.get("max_upper_body_rmse_rad", 0.40)),
        max_rms_jerk_rad_s3=float(eq.get("max_rms_jerk_rad_s3", 350.0)),
        max_acc_power_above_6hz_ratio=float(eq.get("max_acc_power_above_6hz_ratio", 0.30)),
        max_foot_slip_per_step_m=float(eq.get("max_foot_slip_per_step_m", 0.002)),
        max_touchdown_slip_p95_m=float(eq.get("max_touchdown_slip_p95_m", 0.005)),
        max_contact_chatter_per_min=float(eq.get("max_contact_chatter_per_min", 30.0)),
        max_torque_saturation_rate=float(eq.get("max_torque_saturation_rate", 0.05)),
        max_self_collision_mm=float(eq.get("max_self_collision_mm", 2.0)),
        max_joint_limit_violation_rate=float(eq.get("max_joint_limit_violation_rate", 0.0)),
        max_vel_limit_violation_rate=float(eq.get("max_vel_limit_violation_rate", 0.0)),
        max_acc_limit_violation_rate=float(eq.get("max_acc_limit_violation_rate", 0.01)),
        max_root_pos_err_m=float(eq.get("max_root_pos_err_m", 0.50)),
        max_root_ori_err_deg=float(eq.get("max_root_ori_err_deg", 25.0)),
        max_forearm_direction_err_deg=float(eq.get("max_forearm_direction_err_deg", 20.0)),
        max_torso_up_err_deg=float(eq.get("max_torso_up_err_deg", 18.0)),
        max_human_xy_rmse_m=float(eq.get("max_human_xy_rmse_m", 0.30)),
        min_root_xy_range_ratio=float(eq.get("min_root_xy_range_ratio", 0.75)),
        max_root_xy_range_ratio=float(eq.get("max_root_xy_range_ratio", 1.25)),
        min_root_xy_vel_corr=float(eq.get("min_root_xy_vel_corr", 0.45)),
    )

    sonic_raw = rl.get("sonic") or {}
    ramps_raw = sonic_raw.get("standing_ramps") or {}
    ilc_raw = sonic_raw.get("ilc") or {}
    csv_raw = sonic_raw.get("csv_export") or {}
    kin_geo = robot.kinodynamic_geometry
    default_imu = kin_geo.imu_site if (kin_geo is not None and kin_geo.imu_site) else "imu"
    default_torso = kin_geo.torso_body if kin_geo is not None else "torso"
    policy_order = tuple(str(n) for n in (sonic_raw.get("policy_joint_order") or ()))
    if not policy_order:
        policy_order = tuple(j["name"] for j in joints)
    sonic_cfg = SonicTrackerConfig(
        policy_joint_order=policy_order,
        joint_direction_by_joint={
            str(k): float(v)
            for k, v in (sonic_raw.get("joint_direction_by_joint") or {}).items()
        },
        joint_default_pos_by_joint={
            str(k): float(v)
            for k, v in (sonic_raw.get("joint_default_pos_by_joint") or {}).items()
        },
        action_scale=float(sonic_raw.get("action_scale", 0.5)),
        history_length=int(sonic_raw.get("history_length", 10)),
        future_steps=tuple(
            int(k) for k in (sonic_raw.get("future_steps") or range(11))
        ),
        boot_max=float(sonic_raw.get("boot_max", 12.0)),
        fixed_reference_yaw=bool(sonic_raw.get("fixed_reference_yaw", True)),
        imu_site=str(sonic_raw.get("imu_site", default_imu)),
        torso_body=str(sonic_raw.get("torso_body", default_torso)),
        waist_joint=str(sonic_raw["waist_joint"]) if sonic_raw.get("waist_joint") else None,
        head_pd_kp=float(sonic_raw.get("head_pd_kp", 15.0)),
        head_pd_kd=float(sonic_raw.get("head_pd_kd", 1.5)),
        head_torque_limit_nm=float(sonic_raw.get("head_torque_limit_nm", 12.0)),
        standing_ramps=SonicStandingRampConfig(
            enabled=bool(ramps_raw.get("enabled", True)),
            ramp_s=float(ramps_raw.get("ramp_s", 0.8)),
            hold_stand_s=float(ramps_raw.get("hold_stand_s", 0.3)),
            sole_clearance_m=float(ramps_raw.get("sole_clearance_m", 0.003)),
        ),
        ilc=SonicILCConfig(
            enabled=bool(ilc_raw.get("enabled", False)),
            max_evals=int(ilc_raw.get("max_evals", 6)),
            arm_gain=float(ilc_raw.get("arm_gain", 0.35)),
            waist_gain=float(ilc_raw.get("waist_gain", 0.0)),
            leg_compliance_alphas=tuple(
                float(x) for x in (ilc_raw.get("leg_compliance_alphas") or (0.25, 0.45))
            ),
            leg_smooth_sigma_s=float(ilc_raw.get("leg_smooth_sigma_s", 0.05)),
            root_xy_smooth_sigma_s=float(ilc_raw.get("root_xy_smooth_sigma_s", 0.06)),
            arm_smooth_sigma_s=float(ilc_raw.get("arm_smooth_sigma_s", 0.04)),
            joint_cap_rad=float(ilc_raw.get("joint_cap_rad", 0.25)),
            w_chatter=float(ilc_raw.get("w_chatter", 1.0)),
            w_slip_mm=float(ilc_raw.get("w_slip_mm", 35.0)),
            w_td_slip_p95_mm=float(ilc_raw.get("w_td_slip_p95_mm", 10.0)),
            w_dof_rmse=float(ilc_raw.get("w_dof_rmse", 300.0)),
        ),
        csv_export_enabled=bool(csv_raw.get("enabled", True)),
        csv_export_delimiter=str(csv_raw.get("delimiter", ",")),
    )

    rl_tracker = RLTrackerConfig(
        require_for_pipeline=bool(rl.get("require_for_pipeline", True)),
        policy_checkpoint=rl_ckpt,
        control_freq_hz=float(rl.get("control_freq_hz", 50.0)),
        sonic=sonic_cfg,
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
        fall_min_base_height_m=float(fall.get("min_base_height_m", 0.38)),
        fall_max_roll_pitch_rad=float(fall.get("max_roll_pitch_rad", 1.2566)),
        rl_policy_checkpoint=rl_ckpt,
        rl_tracker=rl_tracker,
        joint_names_xml=tuple(j["name"] for j in joints),
        default_standing_dof_pos_xml=dict(robot.default_standing_dof_pos),
        kinodynamic_geometry=robot.kinodynamic_geometry,
    )
