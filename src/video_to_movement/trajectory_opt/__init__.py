"""Trajectory optimization stage: adaptive B-spline smoothing and kinematic limits."""

from .config import (
    RobotLimits,
    TrajectoryOptConfig,
    load_robot_limits,
    load_trajectory_opt_config,
)
from .constraints import (
    audit_physical_constraints,
    enforce_physical_constraints,
    project_kinematic_limits,
    resolve_self_collisions,
    summarize_physical_feasibility,
)
from .optimizer import (
    detect_dance_keyframes,
    optimize_robot_trajectory,
    resample_trajectory,
)
from .runner import load_trajectory_pkl, optimize_trajectory, save_trajectory_pkl

__all__ = [
    "RobotLimits",
    "TrajectoryOptConfig",
    "audit_physical_constraints",
    "detect_dance_keyframes",
    "enforce_physical_constraints",
    "load_robot_limits",
    "load_trajectory_opt_config",
    "load_trajectory_pkl",
    "optimize_robot_trajectory",
    "optimize_trajectory",
    "project_kinematic_limits",
    "resample_trajectory",
    "resolve_self_collisions",
    "save_trajectory_pkl",
    "summarize_physical_feasibility",
]
