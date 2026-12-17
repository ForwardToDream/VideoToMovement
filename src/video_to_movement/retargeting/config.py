"""Configuration dataclasses and YAML loaders for human-to-robot retargeting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from video_to_movement.common import KinodynamicGeometry, PoseLandmarks, load_robot_config


@dataclass(frozen=True)
class JointSpec:
    """Single actuated joint specification parsed from robot_*.yaml."""

    xml_index: int
    name: str
    group: str
    axis: Tuple[float, float, float]
    pos_limit_rad: Tuple[float, float]
    torque_limit_nm: float
    vel_limit_rad_s: float
    acc_limit_rad_s2: float


@dataclass
class RobotSpec:
    """Robot hardware, morphology, and joint ordering specification."""

    name: str
    mjcf_xml: Path
    urdf: Path
    total_mass_kg: float
    num_actuated_dof: int
    joints: List[JointSpec]
    xml_order: List[str]
    actuator_order: List[str]
    xml_to_actuator_indices: List[int]
    default_standing_dof_pos: Dict[str, float] = field(default_factory=dict)
    pose_landmarks: PoseLandmarks | None = None
    kinodynamic_geometry: KinodynamicGeometry | None = None

    @property
    def pos_limits_rad(self) -> Tuple[List[float], List[float]]:
        lo = [j.pos_limit_rad[0] for j in self.joints]
        hi = [j.pos_limit_rad[1] for j in self.joints]
        return lo, hi


@dataclass(frozen=True)
class UnifiedKinodynamicConfig:
    """Robot-agnostic hyperparameters for the U2 unified spatio-temporal kinodynamic solver."""

    output_fps: float = 50.0
    knee_joints: Tuple[str, ...] = ()
    joint_limit_margin_rad: float = 0.02
    # Empirical-Bayes zero-phase perception purification & per-limb observability
    enable_perception_purify: bool = True
    purify_clean_noise_floor_m: float = 0.006
    purify_huber_min_thresh_m: float = 0.045
    purify_max_smooth_sigma_frames: float = 3.2
    purify_leg_obs_full_thresh: float = 0.85
    # Canonical representation & physical feasibility envelope
    use_sole_center_target: bool = False
    max_planar_speed_m_s: float = 1.05
    planar_speed_linear_frac: float = 0.70
    max_yaw_rate_rad_s: float = 3.0
    max_pelvis_z_m: float = 0.755
    min_pelvis_z_m: float = 0.56
    max_gravity_corr_deg: float = 24.0
    # Continuous foot-contact complementarity & strict free-fall gate
    contact_h_sigma_m: float = 0.022
    contact_v_deadzone_m_s: float = 0.10
    contact_v_sigma_m_s: float = 0.30
    flight_clearance_thresh_m: float = 0.12
    flight_az_thresh_m_s2: float = -7.8
    flight_max_duration_s: float = 0.45
    # Coupled Gauss-Newton solver weights
    n_iters: int = 16
    lm_damping: float = 0.9
    max_step_norm_per_frame: float = 0.55
    w_upper_dir: float = 900.0
    w_lower_rel: float = 100.0
    w_pelvis_yaw: float = 50.0
    w_torso_yaw: float = 45.0
    w_torso_up: float = 150.0
    w_foot_yaw: float = 25.0
    w_pelvis_z: float = 30.0
    w_pen: float = 3500.0
    w_self_coll: float = 4500.0
    self_collision_margin_m: float = 0.025
    w_stance_z: float = 2200.0
    w_stance_flat: float = 200.0
    w_swing_z: float = 160.0
    swing_z_soft_cap_m: float = 0.080
    w_com_hull: float = 950.0
    w_com_soft: float = 75.0
    com_heading_frame_hull: bool = True
    com_margin_m: float = 0.018
    com_heel_margin_m: float = 0.045
    com_toe_margin_m: float = 0.035
    com_lat_margin_m: float = 0.015
    com_forward_bias_m: float = 0.018
    support_hull_beta_lo: float = 0.05
    support_hull_beta_hi: float = 0.45
    dcm_cap_m: float = 0.14
    dcm_catch_ratio: float = 0.85
    dcm_push_ratio: float = 0.85
    dcm_bias_coef: float = 0.15
    dcm_bias_cap_m: float = 0.045
    w_slip: float = 480.0
    slip_huber_delta_m: float = 0.020
    w_travel: float = 100.0
    w_prior_base: float = 0.45
    w_prior_low_conf: float = 30.0
    w_limit: float = 2500.0
    min_knee_flex_rad: float = 0.22
    w_knee_flex: float = 900.0
    stance_z_target_m: float = 0.0003
    resample_floor_lift_m: float = 0.0005
    w_vel_root: float = 4.0
    w_vel_leg: float = 2.0
    w_vel_arm: float = 1.0
    w_acc_root_xy: float = 95.0
    w_acc_root: float = 45.0
    w_acc_leg: float = 20.0
    w_acc_arm: float = 8.0


@dataclass
class RetargetingConfig:
    """Settings for U2 unified spatio-temporal kinodynamic motion retargeting."""

    robot: str = ""
    unified: UnifiedKinodynamicConfig = field(default_factory=UnifiedKinodynamicConfig)

    @property
    def output_fps(self) -> float:
        return self.unified.output_fps


def load_robot_spec(path: str | Path) -> RobotSpec:
    """Load RobotSpec from config/robots/*/robot_*.yaml."""
    robot = load_robot_config(path)
    if (
        not robot.joints
        or robot.name is None
        or robot.mjcf_xml is None
        or robot.urdf is None
        or robot.total_mass_kg is None
        or robot.num_actuated_dof is None
        or robot.xml_order is None
        or robot.actuator_order is None
        or robot.xml_to_actuator_indices is None
    ):
        raise ValueError(f"Retargeting requires robot model, morphology and joint orders in {path}")

    return RobotSpec(
        name=robot.name,
        mjcf_xml=robot.mjcf_xml,
        urdf=robot.urdf,
        total_mass_kg=robot.total_mass_kg,
        num_actuated_dof=robot.num_actuated_dof,
        joints=[JointSpec(**joint) for joint in robot.joints],
        xml_order=robot.xml_order,
        actuator_order=robot.actuator_order,
        xml_to_actuator_indices=robot.xml_to_actuator_indices,
        default_standing_dof_pos=robot.default_standing_dof_pos,
        pose_landmarks=robot.pose_landmarks,
        kinodynamic_geometry=robot.kinodynamic_geometry,
    )


def _load_unified_config(raw_unified: dict) -> UnifiedKinodynamicConfig:
    d = UnifiedKinodynamicConfig()
    can = raw_unified.get("canonical") or {}
    sol = raw_unified.get("solver") or {}
    return UnifiedKinodynamicConfig(
        output_fps=float(raw_unified.get("output_fps", d.output_fps)),
        knee_joints=tuple(str(x) for x in (raw_unified.get("knee_joints") or ())),
        joint_limit_margin_rad=float(raw_unified.get("joint_limit_margin_rad", d.joint_limit_margin_rad)),
        enable_perception_purify=bool(can.get("enable_perception_purify", d.enable_perception_purify)),
        purify_clean_noise_floor_m=float(can.get("purify_clean_noise_floor_m", d.purify_clean_noise_floor_m)),
        purify_huber_min_thresh_m=float(can.get("purify_huber_min_thresh_m", d.purify_huber_min_thresh_m)),
        purify_max_smooth_sigma_frames=float(
            can.get("purify_max_smooth_sigma_frames", d.purify_max_smooth_sigma_frames)
        ),
        purify_leg_obs_full_thresh=float(can.get("purify_leg_obs_full_thresh", d.purify_leg_obs_full_thresh)),
        use_sole_center_target=bool(can.get("use_sole_center_target", d.use_sole_center_target)),
        max_planar_speed_m_s=float(can.get("max_planar_speed_m_s", d.max_planar_speed_m_s)),
        planar_speed_linear_frac=float(can.get("planar_speed_linear_frac", d.planar_speed_linear_frac)),
        max_yaw_rate_rad_s=float(can.get("max_yaw_rate_rad_s", d.max_yaw_rate_rad_s)),
        max_pelvis_z_m=float(can.get("max_pelvis_z_m", d.max_pelvis_z_m)),
        min_pelvis_z_m=float(can.get("min_pelvis_z_m", d.min_pelvis_z_m)),
        max_gravity_corr_deg=float(can.get("max_gravity_corr_deg", d.max_gravity_corr_deg)),
        contact_h_sigma_m=float(can.get("contact_h_sigma_m", d.contact_h_sigma_m)),
        contact_v_deadzone_m_s=float(can.get("contact_v_deadzone_m_s", d.contact_v_deadzone_m_s)),
        contact_v_sigma_m_s=float(can.get("contact_v_sigma_m_s", d.contact_v_sigma_m_s)),
        flight_clearance_thresh_m=float(can.get("flight_clearance_thresh_m", d.flight_clearance_thresh_m)),
        flight_az_thresh_m_s2=float(can.get("flight_az_thresh_m_s2", d.flight_az_thresh_m_s2)),
        flight_max_duration_s=float(can.get("flight_max_duration_s", d.flight_max_duration_s)),
        n_iters=int(sol.get("n_iters", d.n_iters)),
        lm_damping=float(sol.get("lm_damping", d.lm_damping)),
        max_step_norm_per_frame=float(sol.get("max_step_norm_per_frame", d.max_step_norm_per_frame)),
        w_upper_dir=float(sol.get("w_upper_dir", d.w_upper_dir)),
        w_lower_rel=float(sol.get("w_lower_rel", d.w_lower_rel)),
        w_pelvis_yaw=float(sol.get("w_pelvis_yaw", d.w_pelvis_yaw)),
        w_torso_yaw=float(sol.get("w_torso_yaw", d.w_torso_yaw)),
        w_torso_up=float(sol.get("w_torso_up", d.w_torso_up)),
        w_foot_yaw=float(sol.get("w_foot_yaw", d.w_foot_yaw)),
        w_pelvis_z=float(sol.get("w_pelvis_z", d.w_pelvis_z)),
        w_pen=float(sol.get("w_pen", d.w_pen)),
        w_self_coll=float(sol.get("w_self_coll", d.w_self_coll)),
        self_collision_margin_m=float(sol.get("self_collision_margin_m", d.self_collision_margin_m)),
        w_stance_z=float(sol.get("w_stance_z", d.w_stance_z)),
        w_stance_flat=float(sol.get("w_stance_flat", d.w_stance_flat)),
        w_swing_z=float(sol.get("w_swing_z", d.w_swing_z)),
        swing_z_soft_cap_m=float(sol.get("swing_z_soft_cap_m", d.swing_z_soft_cap_m)),
        w_com_hull=float(sol.get("w_com_hull", d.w_com_hull)),
        w_com_soft=float(sol.get("w_com_soft", d.w_com_soft)),
        com_heading_frame_hull=bool(sol.get("com_heading_frame_hull", d.com_heading_frame_hull)),
        com_margin_m=float(sol.get("com_margin_m", d.com_margin_m)),
        com_heel_margin_m=float(sol.get("com_heel_margin_m", d.com_heel_margin_m)),
        com_toe_margin_m=float(sol.get("com_toe_margin_m", d.com_toe_margin_m)),
        com_lat_margin_m=float(sol.get("com_lat_margin_m", d.com_lat_margin_m)),
        com_forward_bias_m=float(sol.get("com_forward_bias_m", d.com_forward_bias_m)),
        support_hull_beta_lo=float(sol.get("support_hull_beta_lo", d.support_hull_beta_lo)),
        support_hull_beta_hi=float(sol.get("support_hull_beta_hi", d.support_hull_beta_hi)),
        dcm_cap_m=float(sol.get("dcm_cap_m", d.dcm_cap_m)),
        dcm_catch_ratio=float(sol.get("dcm_catch_ratio", d.dcm_catch_ratio)),
        dcm_push_ratio=float(sol.get("dcm_push_ratio", d.dcm_push_ratio)),
        dcm_bias_coef=float(sol.get("dcm_bias_coef", d.dcm_bias_coef)),
        dcm_bias_cap_m=float(sol.get("dcm_bias_cap_m", d.dcm_bias_cap_m)),
        w_slip=float(sol.get("w_slip", d.w_slip)),
        slip_huber_delta_m=float(sol.get("slip_huber_delta_m", d.slip_huber_delta_m)),
        w_travel=float(sol.get("w_travel", d.w_travel)),
        w_prior_base=float(sol.get("w_prior_base", d.w_prior_base)),
        w_prior_low_conf=float(sol.get("w_prior_low_conf", d.w_prior_low_conf)),
        w_limit=float(sol.get("w_limit", d.w_limit)),
        min_knee_flex_rad=float(sol.get("min_knee_flex_rad", d.min_knee_flex_rad)),
        w_knee_flex=float(sol.get("w_knee_flex", d.w_knee_flex)),
        stance_z_target_m=float(sol.get("stance_z_target_m", d.stance_z_target_m)),
        resample_floor_lift_m=float(sol.get("resample_floor_lift_m", d.resample_floor_lift_m)),
        w_vel_root=float(sol.get("w_vel_root", d.w_vel_root)),
        w_vel_leg=float(sol.get("w_vel_leg", d.w_vel_leg)),
        w_vel_arm=float(sol.get("w_vel_arm", d.w_vel_arm)),
        w_acc_root_xy=float(sol.get("w_acc_root_xy", d.w_acc_root_xy)),
        w_acc_root=float(sol.get("w_acc_root", d.w_acc_root)),
        w_acc_leg=float(sol.get("w_acc_leg", d.w_acc_leg)),
        w_acc_arm=float(sol.get("w_acc_arm", d.w_acc_arm)),
    )


def load_retargeting_config(path: str | Path) -> RetargetingConfig:
    """Load RetargetingConfig from config/robots/*/retargeting_*.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    rt = raw.get("retargeting", raw)
    unified = _load_unified_config(rt.get("unified_kinodynamic") or {})
    return RetargetingConfig(
        robot=str(rt.get("robot", "")),
        unified=unified,
    )
