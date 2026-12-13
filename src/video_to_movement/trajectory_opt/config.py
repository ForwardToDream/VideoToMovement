"""Configuration dataclasses and YAML loaders for trajectory optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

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
    foot_l_bodies: Tuple[str, ...] = ("leg_l6_link", "toe_l6_front")
    foot_r_bodies: Tuple[str, ...] = ("leg_r6_link", "toe_r6_front")


@dataclass
class TrajectoryOptConfig:
    """Settings parsed from config/robots/*/trajectory_opt_*.yaml."""

    robot: str = "roban_s17"
    output_fps: float = 50.0
    method: str = "bspline"
    bspline_degree: int = 5
    knot_interval_s: float = 0.06
    savgol_window_length: int = 11
    savgol_polyorder: int = 3
    quintic_segment_s: float = 0.20

    group_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "waist": 1.2,
            "left_arm": 1.5,
            "right_arm": 1.5,
            "left_leg": 1.0,
            "right_leg": 1.0,
            "root_pos": 2.0,
            "root_rot": 2.0,
        }
    )
    weight_acc: float = 0.05
    weight_jerk: float = 1.0
    dof_cutoff_hz: float = 3.5
    root_pos_cutoff_hz: float = 2.5
    root_rot_cutoff_hz: float = 3.0
    keyframe_locking_weight: float = 3.0

    adaptive_enabled: bool = True
    feature_joints: List[str] = field(
        default_factory=lambda: [
            "waist_yaw_joint",
            "zarm_l1_joint",
            "zarm_l2_joint",
            "zarm_l4_joint",
            "zarm_r1_joint",
            "zarm_r2_joint",
            "zarm_r4_joint",
        ]
    )
    velocity_peak_percentile: float = 85.0
    keyframe_window_s: float = 0.08
    min_keyframe_gap_s: float = 0.25
    jerk_scale_keyframe: float = 0.15
    jerk_scale_idle: float = 1.50

    joint_limit_margin_rad: float = 0.02
    enforce_velocity_limits: bool = True
    enforce_acceleration_limits: bool = True
    min_knee_angle_rad: float = 0.08
    knee_joints: List[str] = field(
        default_factory=lambda: ["leg_l4_joint", "leg_r4_joint"]
    )
    enforce_ground_non_penetration: bool = True
    enforce_ground_contact: bool = True
    ground_height_m: float = 0.0
    ground_lift_smooth_sigma_frames: float = 2.5
    ground_contact_smooth_sigma_frames: float = 4.0
    enforce_self_collision_resolution: bool = True
    self_collision_margin_m: float = 0.008
    enforce_upper_body_torque_limit: bool = True
    inplace_root_xy_bound_m: float = 0.0


def load_robot_limits(robot_cfg_path: str | Path) -> RobotLimits:
    """Load joint limits in XML order from robot_*.yaml."""
    robot = load_robot_config(robot_cfg_path)
    joints = robot.joints
    if not joints:
        raise ValueError(f"Robot joint limits are missing in {robot_cfg_path}")
    landmarks = robot.pose_landmarks
    foot_l_bodies = (
        (landmarks.ankles[0], landmarks.toes[0])
        if landmarks is not None
        else ("leg_l6_link", "toe_l6_front")
    )
    foot_r_bodies = (
        (landmarks.ankles[1], landmarks.toes[1])
        if landmarks is not None
        else ("leg_r6_link", "toe_r6_front")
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
    bs = to.get("bspline", {}) or {}
    ab = to.get("ablation_profiles", {}) or {}
    sg = ab.get("savgol", {}) or {}
    qp = ab.get("quintic_poly", {}) or {}
    w = to.get("weights", {}) or {}
    pw = w.get("posture_tracking", {}) or {}
    ad = to.get("adaptive_smoothing", {}) or {}
    co = to.get("constraints", {}) or {}

    defaults = TrajectoryOptConfig()
    feature_joints = (
        [str(x) for x in ad["feature_joints"]]
        if ad.get("feature_joints") is not None
        else list(defaults.feature_joints)
    )

    return TrajectoryOptConfig(
        robot=str(to.get("robot", "roban_s17")),
        output_fps=float(to.get("output_fps", 50.0)),
        method=str(to.get("method", "bspline")),
        bspline_degree=int(bs.get("degree", 5)),
        knot_interval_s=float(bs.get("knot_interval_s", 0.06)),
        savgol_window_length=int(sg.get("window_length", 11)),
        savgol_polyorder=int(sg.get("polyorder", 3)),
        quintic_segment_s=float(qp.get("segment_duration_s", 0.20)),
        group_weights={
            "waist": float(pw.get("waist", 1.2)),
            "left_arm": float(pw.get("left_arm", 1.5)),
            "right_arm": float(pw.get("right_arm", 1.5)),
            "left_leg": float(pw.get("left_leg", 1.0)),
            "right_leg": float(pw.get("right_leg", 1.0)),
            "root_pos": float(pw.get("root_pos", 2.0)),
            "root_rot": float(pw.get("root_rot", 2.0)),
        },
        weight_acc=float(w.get("acceleration", 0.05)),
        weight_jerk=float(w.get("jerk", 1.0)),
        dof_cutoff_hz=float(bs.get("dof_cutoff_hz", 3.5)),
        root_pos_cutoff_hz=float(bs.get("root_pos_cutoff_hz", 2.5)),
        root_rot_cutoff_hz=float(bs.get("root_rot_cutoff_hz", 3.0)),
        keyframe_locking_weight=float(w.get("keyframe_locking", 3.0)),
        adaptive_enabled=bool(ad.get("enabled", True)),
        feature_joints=feature_joints,
        velocity_peak_percentile=float(ad.get("velocity_peak_percentile", 85.0)),
        keyframe_window_s=float(ad.get("keyframe_window_s", 0.08)),
        min_keyframe_gap_s=float(ad.get("min_keyframe_gap_s", 0.25)),
        jerk_scale_keyframe=float(ad.get("jerk_weight_scale_at_keyframe", 0.15)),
        jerk_scale_idle=float(ad.get("jerk_weight_scale_at_idle", 1.50)),
        joint_limit_margin_rad=float(co.get("joint_limit_margin_rad", 0.02)),
        enforce_velocity_limits=bool(co.get("enforce_velocity_limits", True)),
        enforce_acceleration_limits=bool(co.get("enforce_acceleration_limits", True)),
        min_knee_angle_rad=float(co.get("min_knee_angle_rad", 0.08)),
        knee_joints=[
            str(x) for x in (co.get("knee_joints") or ["leg_l4_joint", "leg_r4_joint"])
        ],
        enforce_ground_non_penetration=bool(
            co.get("enforce_ground_non_penetration", True)
        ),
        enforce_ground_contact=bool(co.get("enforce_ground_contact", True)),
        ground_height_m=float(co.get("ground_height_m", 0.0)),
        ground_lift_smooth_sigma_frames=float(
            co.get("ground_lift_smooth_sigma_frames", 2.5)
        ),
        ground_contact_smooth_sigma_frames=float(
            co.get("ground_contact_smooth_sigma_frames", 4.0)
        ),
        enforce_self_collision_resolution=bool(
            co.get("enforce_self_collision_resolution", True)
        ),
        self_collision_margin_m=float(co.get("self_collision_margin_m", 0.008)),
        enforce_upper_body_torque_limit=bool(
            co.get("enforce_upper_body_torque_limit", True)
        ),
        inplace_root_xy_bound_m=float(co.get("inplace_root_xy_bound_m", 0.0)),
    )
