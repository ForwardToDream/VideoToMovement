"""Trajectory stage: resampling, FK CoM computation, and hard physical feasibility auditing."""

from .config import (
    RobotLimits,
    TrajectoryOptConfig,
    load_robot_limits,
    load_trajectory_opt_config,
)
from .constraints import (
    audit_physical_constraints,
    summarize_physical_feasibility,
)
from .optimizer import (
    optimize_robot_trajectory,
    resample_trajectory,
)
from .runner import load_trajectory_pkl, optimize_trajectory, save_trajectory_pkl

__all__ = [
    "RobotLimits",
    "TrajectoryOptConfig",
    "audit_physical_constraints",
    "load_robot_limits",
    "load_trajectory_opt_config",
    "load_trajectory_pkl",
    "optimize_robot_trajectory",
    "optimize_trajectory",
    "resample_trajectory",
    "save_trajectory_pkl",
    "summarize_physical_feasibility",
]
