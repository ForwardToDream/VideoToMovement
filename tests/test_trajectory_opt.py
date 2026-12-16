"""Unit tests for trajectory resampling and non-destructive physical feasibility auditing."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from video_to_movement.common.schemas import RobotTrajectoryData
from video_to_movement.trajectory_opt import (
    RobotLimits,
    TrajectoryOptConfig,
    audit_physical_constraints,
    load_robot_limits,
    load_trajectory_opt_config,
    load_trajectory_pkl,
    optimize_robot_trajectory,
    optimize_trajectory,
    summarize_physical_feasibility,
)


def _make_clean_standing_traj(t_len: int = 50, fps: float = 50.0) -> RobotTrajectoryData:
    from video_to_movement.common import load_robot_config

    robot = load_robot_config("config/robots/roban_s17/robot_roban_s17.yaml")
    names = list(robot.xml_order or ())
    t = np.arange(t_len, dtype=np.float64) / fps
    stand = np.array([robot.default_standing_dof_pos.get(n, 0.0) for n in names], dtype=np.float64)
    dof = np.tile(stand, (t_len, 1))
    dof[:, names.index("zarm_l1_joint")] += 0.25 * np.sin(2.0 * np.pi * 0.5 * t)
    dof[:, names.index("zarm_r1_joint")] -= 0.25 * np.sin(2.0 * np.pi * 0.5 * t)

    root_pos = np.tile(np.array([0.0, 0.0, 0.775]), (t_len, 1))
    root_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (t_len, 1))
    return RobotTrajectoryData(
        robot_name="roban_s17",
        fps=fps,
        root_pos=root_pos,
        root_rot=root_rot,
        dof_pos=dof,
        joint_names=names,
        quat_order="xyzw",
        foot_contact=np.ones((t_len, 2), dtype=np.float32),
    )


def test_trajectory_resample_audit_and_pkl_roundtrip(tmp_path):
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")

    # 30 Hz -> resampled to 50 Hz
    traj30 = _make_clean_standing_traj(t_len=30, fps=30.0)
    opt = optimize_robot_trajectory(traj30, limits=limits, cfg=cfg)
    assert opt.fps == 50.0
    assert opt.dof_pos.shape[0] > traj30.dof_pos.shape[0]
    assert opt.dof_vel is not None and np.all(np.isfinite(opt.dof_vel))
    assert opt.dof_acc is not None and np.all(np.isfinite(opt.dof_acc))
    assert opt.com_pos is not None and opt.com_pos.shape == (opt.dof_pos.shape[0], 3)
    assert opt.metadata["trajectory_opt"]["method"] == "kinodynamic_audit"
    assert opt.metadata["physical_feasibility"]["status"] == "passed"

    # 50 Hz -> preserved identically without distortion
    traj50 = _make_clean_standing_traj(t_len=50, fps=50.0)
    out_traj = optimize_trajectory(traj50, output_dir=tmp_path)
    np.testing.assert_array_equal(out_traj.dof_pos, traj50.dof_pos)
    np.testing.assert_array_equal(out_traj.root_pos, traj50.root_pos)
    assert (tmp_path / "optimized.pkl").is_file()
    reloaded = load_trajectory_pkl(tmp_path / "optimized.pkl")
    np.testing.assert_array_equal(reloaded.dof_vel, out_traj.dof_vel)
    np.testing.assert_array_equal(reloaded.dof_acc, out_traj.dof_acc)
    assert reloaded.metadata == out_traj.metadata


def test_physical_constraint_audit_flags_violations_and_incomplete_checks():
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")

    # 1) Ground penetration + excessive arm spike -> failed
    traj = _make_clean_standing_traj(t_len=30, fps=50.0)
    traj.root_pos[:, 2] = 0.50
    traj.dof_pos[15, limits.joint_names.index("zarm_l2_joint")] = 2.5
    opt_bad = optimize_robot_trajectory(traj, limits=limits, cfg=cfg)
    audit = opt_bad.metadata["physical_constraints"]
    feas = opt_bad.metadata["physical_feasibility"]
    assert audit["ground_penetration_frame_rate"] > 0.9
    assert audit["peak_acc_ratio"] > 1.0
    assert feas["status"] == "failed"
    assert "ground_penetration" in feas["violations"]
    assert "joint_acceleration" in feas["violations"]

    # 2) Without MJCF, MuJoCo geometric checks are marked unchecked ("incomplete")
    dof = np.r_[np.full(10, -1.0), np.linspace(-1.0, 1.0, 20), np.ones(10)][:, None]
    dt = 0.02
    vel = np.gradient(dof, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    simple_limits = RobotLimits(
        joint_names=["joint"],
        pos_min=np.array([-1.0]),
        pos_max=np.array([1.0]),
        vel_max=np.array([0.25]),
        acc_max=np.array([2.0]),
        torque_max=np.array([1.0]),
        groups=["arm"],
    )
    audit_no_mj = audit_physical_constraints(
        np.zeros((len(dof), 3)),
        np.tile([0, 0, 0, 1], (len(dof), 1)),
        dof,
        vel,
        acc,
        1 / dt,
        simple_limits,
        TrajectoryOptConfig(),
    )
    res_fail = summarize_physical_feasibility(audit_no_mj, TrajectoryOptConfig())
    assert res_fail["status"] == "failed"
    assert "self_collision" in res_fail["unchecked"]

    res_inc = summarize_physical_feasibility(
        audit_no_mj,
        TrajectoryOptConfig(enforce_velocity_limits=False, enforce_acceleration_limits=False),
    )
    assert res_inc["status"] == "incomplete"


@pytest.mark.parametrize("num_frames,input_fps", [(12, 50.0), (12, 30.0), (1, 50.0)])
def test_wxyz_audit_preserves_base_orientation(num_frames, input_fps):
    limits = replace(load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml"), mjcf_xml=None)
    traj = RobotTrajectoryData(
        robot_name="roban_s17",
        fps=input_fps,
        root_pos=np.tile([0.0, 0.0, 0.77], (num_frames, 1)),
        root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (num_frames, 1)),
        dof_pos=np.zeros((num_frames, len(limits.joint_names))),
        joint_names=limits.joint_names,
        quat_order="wxyz",
    )
    opt = optimize_robot_trajectory(traj, limits, TrajectoryOptConfig())
    assert opt.quat_order == "xyzw"
    np.testing.assert_allclose(opt.root_rot, np.tile([0, 0, 0, 1], (opt.root_rot.shape[0], 1)))


def test_audit_rejects_mismatched_joint_columns():
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    traj = _make_clean_standing_traj()
    with pytest.raises(ValueError, match="joint order"):
        optimize_robot_trajectory(
            replace(traj, joint_names=traj.joint_names[::-1]),
            limits,
            TrajectoryOptConfig(),
        )
    with pytest.raises(ValueError, match="21 joint columns"):
        optimize_robot_trajectory(
            replace(traj, joint_names=[], dof_pos=traj.dof_pos[:, :-1]),
            limits,
            TrajectoryOptConfig(),
        )
