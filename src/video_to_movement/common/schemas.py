"""Unified data structures bridging human motion extraction and robot control."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class HumanMotionData:
    """Standardized 3D human motion representation (SMPL / SMPL-X + contacts)."""

    fps: float
    model_type: str  # e.g., "smpl" or "smplx"
    root_transl: np.ndarray  # (T, 3) world-frame root translation [m]
    global_orient: np.ndarray  # (T, 3) or (T, 4) root orientation
    body_pose: np.ndarray  # (T, J*3) axis-angle or (T, J, 3, 3)
    betas: Optional[np.ndarray] = None  # (10,) or (16,) body shape params
    left_hand_pose: Optional[np.ndarray] = None
    right_hand_pose: Optional[np.ndarray] = None
    foot_contact: Optional[np.ndarray] = None  # (T, 2) [left, right] binary/prob contact
    keypoints_3d: Optional[np.ndarray] = None  # (T, K, 3) world-frame 3D joints [m]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RobotTrajectoryData:
    """Standardized humanoid robot motion trajectory compatible with GMR & optimizers."""

    robot_name: str
    fps: float
    root_pos: np.ndarray  # (T, 3) base/pelvis position in world frame [m]
    root_rot: np.ndarray  # (T, 4) base orientation quaternion (specify quat_order)
    dof_pos: np.ndarray  # (T, N_dof) joint positions [rad]
    joint_names: List[str] = field(default_factory=list)  # column names in DOF array order
    quat_order: str = "xyzw"  # explicitly track "xyzw" vs "wxyz"
    dof_vel: Optional[np.ndarray] = None  # (T, N_dof) [rad/s]
    dof_acc: Optional[np.ndarray] = None  # (T, N_dof) [rad/s^2]
    foot_contact: Optional[np.ndarray] = None  # (T, 2) [left, right]
    com_pos: Optional[np.ndarray] = None  # (T, 3) center of mass [m]
    metadata: Dict[str, Any] = field(default_factory=dict)


def require_joint_order(
    trajectory: RobotTrajectoryData, expected: Sequence[str | None],
) -> None:
    """Check target joint count and order. Unnamed legacy data uses the target order."""
    if trajectory.dof_pos.ndim != 2 or trajectory.dof_pos.shape[1] != len(expected):
        raise ValueError(
            f"Expected {len(expected)} joint columns, got dof_pos shape {trajectory.dof_pos.shape}"
        )
    if trajectory.joint_names and list(trajectory.joint_names) != list(expected):
        raise ValueError(
            f"Trajectory joint order {list(trajectory.joint_names)} does not match "
            f"target joint order {list(expected)}"
        )
