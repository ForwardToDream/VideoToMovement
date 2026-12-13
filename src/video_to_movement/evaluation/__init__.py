"""Evaluation stage: smoothness, kinematic limits, tracking, and stability metrics."""

from .fidelity import compute_motion_fidelity
from .metrics import (
    PhysicsLimitAudit,
    compute_rl_execution_metrics,
    compute_tracking_and_stability_metrics,
    compute_trajectory_metrics,
    compute_vision_metrics,
    save_evaluation_report,
)

__all__ = [
    "PhysicsLimitAudit",
    "compute_motion_fidelity",
    "compute_rl_execution_metrics",
    "compute_tracking_and_stability_metrics",
    "compute_trajectory_metrics",
    "compute_vision_metrics",
    "save_evaluation_report",
]
