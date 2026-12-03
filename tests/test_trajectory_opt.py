"""Unit tests for trajectory optimization (B-spline, quintic, savgol, limits)."""

from __future__ import annotations

import numpy as np
import pytest

from video_to_movement.common.schemas import RobotTrajectoryData
from video_to_movement.trajectory_opt import (
    load_robot_limits,
    load_trajectory_opt_config,
    optimize_robot_trajectory,
    optimize_trajectory,
)


def _make_noisy_traj(t_len: int = 60, fps: float = 30.0) -> RobotTrajectoryData:
    t = np.arange(t_len, dtype=np.float64) / fps
    rng = np.random.default_rng(42)

    dof = np.zeros((t_len, 21), dtype=np.float64)
    # Smooth arm wave + sharp pop accent at t=1.0s + high-frequency jitter
    dof[:, 13] = 0.6 * np.sin(2.0 * np.pi * 0.5 * t) + 0.04 * rng.standard_normal(t_len)
    dof[:, 17] = -0.6 * np.sin(2.0 * np.pi * 0.5 * t) + 0.04 * rng.standard_normal(t_len)
    dof[28:33, 14] += 0.9  # sharp beat accent
    dof[:, 4] = 0.25  # knees
    dof[:, 10] = 0.25

    root_pos = np.zeros((t_len, 3), dtype=np.float64)
    root_pos[:, 2] = 0.77 + 0.015 * np.sin(2.0 * np.pi * t) + 0.005 * rng.standard_normal(t_len)
    root_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (t_len, 1))

    return RobotTrajectoryData(
        robot_name="roban_s17",
        fps=fps,
        root_pos=root_pos,
        root_rot=root_rot,
        dof_pos=dof,
        joint_names=load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml").joint_names,
        quat_order="xyzw",
        foot_contact=np.ones((t_len, 2), dtype=np.float32),
    )


@pytest.mark.parametrize("method", ["bspline", "quintic_poly", "savgol"])
def test_trajectory_optimization_methods_reduce_jerk_and_respect_limits(method, tmp_path):
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")
    cfg.method = method

    traj = _make_noisy_traj(t_len=60, fps=30.0)
    opt = optimize_robot_trajectory(traj, limits=limits, cfg=cfg)

    assert opt.fps == 50.0
    assert opt.dof_pos.shape[0] > traj.dof_pos.shape[0]
    assert opt.dof_vel is not None and np.all(np.isfinite(opt.dof_vel))
    assert opt.dof_acc is not None and np.all(np.isfinite(opt.dof_acc))

    stats = opt.metadata["trajectory_opt"]
    assert stats["optimized_msj"] < stats["raw_msj"]
    assert stats["jerk_reduction_ratio"] > 2.0

    # Position limits strictly satisfied
    assert np.all(opt.dof_pos >= limits.pos_min - 1e-6)
    assert np.all(opt.dof_pos <= limits.pos_max + 1e-6)

    if method == "bspline":
        # Verify runner writes optimized.pkl
        out_traj = optimize_trajectory(traj, output_dir=tmp_path)
        assert (tmp_path / "optimized.pkl").is_file()
        assert out_traj.dof_pos.shape == opt.dof_pos.shape
        assert stats["amplitude_retention_ratio"] > 0.85


def test_calibrated_bspline_suppresses_hf_jitter_and_smooths_root_rot():
    from scipy.spatial.transform import Rotation as R

    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")
    t_len, fps = 90, 30.0
    t = np.arange(t_len, dtype=np.float64) / fps

    dof = np.zeros((t_len, 21), dtype=np.float64)
    # 1.0 Hz dance motion + 7 Hz jitter
    dof[:, 13] = 0.5 * np.sin(2.0 * np.pi * 1.0 * t) + 0.08 * np.sin(2.0 * np.pi * 7.0 * t)
    dof[:, 4] = 0.25
    dof[:, 10] = 0.25
    yaw = 0.2 * np.sin(2.0 * np.pi * 0.8 * t) + 0.06 * np.sin(2.0 * np.pi * 8.0 * t)
    root_rot = R.from_euler("xyz", np.column_stack([np.zeros_like(yaw), np.zeros_like(yaw), yaw])).as_quat()
    traj = RobotTrajectoryData(
        robot_name="roban_s17",
        fps=fps,
        root_pos=np.tile([0.0, 0.0, 0.77], (t_len, 1)),
        root_rot=root_rot,
        dof_pos=dof,
        joint_names=limits.joint_names,
        quat_order="xyzw",
    )
    opt = optimize_robot_trajectory(traj, limits=limits, cfg=cfg)
    assert opt.metadata["trajectory_opt"]["jerk_reduction_ratio"] > 10.0
    assert opt.metadata["trajectory_opt"]["amplitude_retention_ratio"] > 0.85

    yaw_opt = R.from_quat(opt.root_rot).as_euler("xyz")[:, 2]
    t_out = np.arange(yaw_opt.shape[0], dtype=np.float64) / opt.fps
    yaw_clean = 0.2 * np.sin(2.0 * np.pi * 0.8 * t_out)
    assert float(np.sqrt(np.mean((yaw_opt - yaw_clean) ** 2))) < 0.02
