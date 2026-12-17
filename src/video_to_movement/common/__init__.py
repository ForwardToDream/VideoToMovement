"""Common data schemas shared across vision, retargeting, optimization, and control."""

from .frames import fit_frame
from .geometry import (
    align_quat_hemisphere,
    compute_self_collision_residuals,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    resolve_self_collision_geom_pairs,
)
from .grounding import (
    compute_foot_contact_diagnostics,
    compute_local_floor_baseline,
    detect_human_foot_contacts_hysteresis,
    estimate_smpl24_flight_clearance,
    fit_floor_plane_heights,
)
from .motion_io import load_human_motion, save_human_motion, validate_human_motion
from .robot_config import KinodynamicGeometry, PoseLandmarks, RobotConfig, load_robot_config
from .schemas import HumanMotionData, RobotTrajectoryData, require_joint_order
from .trajectory_io import (
    load_robot_trajectory,
    load_trajectory_pkl,
    save_robot_trajectory,
    save_trajectory_pkl,
    slice_robot_trajectory,
    validate_robot_trajectory,
)

__all__ = [
    "HumanMotionData",
    "KinodynamicGeometry",
    "PoseLandmarks",
    "RobotConfig",
    "RobotTrajectoryData",
    "align_quat_hemisphere",
    "compute_foot_contact_diagnostics",
    "compute_local_floor_baseline",
    "compute_self_collision_residuals",
    "detect_human_foot_contacts_hysteresis",
    "estimate_smpl24_flight_clearance",
    "fit_floor_plane_heights",
    "fit_frame",
    "load_human_motion",
    "load_robot_config",
    "load_robot_trajectory",
    "load_trajectory_pkl",
    "quat_wxyz_to_xyzw",
    "quat_xyzw_to_wxyz",
    "require_joint_order",
    "resolve_self_collision_geom_pairs",
    "save_human_motion",
    "save_robot_trajectory",
    "save_trajectory_pkl",
    "slice_robot_trajectory",
    "validate_human_motion",
    "validate_robot_trajectory",
]
