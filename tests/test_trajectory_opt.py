"""Unit tests for trajectory optimization (B-spline, quintic, savgol, limits)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from video_to_movement.common.schemas import RobotTrajectoryData
from video_to_movement.trajectory_opt import (
    RobotLimits,
    TrajectoryOptConfig,
    enforce_physical_constraints,
    load_robot_limits,
    load_trajectory_pkl,
    load_trajectory_opt_config,
    optimize_robot_trajectory,
    optimize_trajectory,
)
from video_to_movement.trajectory_opt.constraints import summarize_physical_feasibility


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
        reloaded = load_trajectory_pkl(tmp_path / "optimized.pkl")
        np.testing.assert_array_equal(reloaded.dof_vel, out_traj.dof_vel)
        np.testing.assert_array_equal(reloaded.dof_acc, out_traj.dof_acc)
        assert reloaded.metadata == out_traj.metadata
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


def test_unified_physical_constraints_enforced_and_audited():
    """Verify acceleration projection, FK ground non-penetration, min knee, and ID torque audit."""
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")

    t_len, fps = 50, 50.0
    dt = 1.0 / fps
    dof = np.zeros((t_len, len(limits.joint_names)), dtype=np.float64)
    # Deliberately violate min knee angle (straight leg = 0.0) and inject huge arm spike
    dof[20:24, 14] += 1.8
    dof[24:28, 14] -= 1.8
    dof_vel = np.gradient(dof, dt, axis=0)
    dof_acc = np.gradient(dof_vel, dt, axis=0)
    assert float(np.max(np.abs(dof_acc) / limits.acc_max[None, :])) > 3.0

    # Deliberately drop root_pos.z into the floor
    root_pos = np.tile(np.array([0.0, 0.0, 0.55]), (t_len, 1))
    root_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (t_len, 1))

    r_out, _, _, _, com_out, audit = enforce_physical_constraints(
        root_pos=root_pos,
        root_rot_xyzw=root_rot,
        dof_pos=dof,
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        fps=fps,
        limits=limits,
        cfg=cfg,
    )

    assert audit["pos_limit_violation_rate"] == 0.0
    assert audit["vel_limit_violation_rate"] == 0.0
    assert audit["acc_limit_violation_rate"] == 0.0
    assert audit["peak_acc_ratio"] <= 1.005
    assert audit["min_knee_angle_rad"] >= cfg.min_knee_angle_rad - 1e-4
    assert audit["ground_penetration_frame_rate"] == 0.0
    assert audit["worst_ground_penetration_mm"] < 1.0
    assert float(np.mean(r_out[:, 2])) > 0.65
    assert com_out is not None and com_out.shape == (t_len, 3)
    assert np.isfinite(audit["upper_body_peak_torque_ratio"])


def test_infeasible_export_reports_violations_after_projection():
    dof = np.r_[np.full(250, -1.0), np.linspace(-1.0, 1.0, 90), np.ones(160)][:, None]
    dt = 0.02
    vel = np.gradient(dof, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    limits = RobotLimits(
        joint_names=["joint"], pos_min=np.array([-1.0]), pos_max=np.array([1.0]),
        vel_max=np.array([0.25]), acc_max=np.array([2.0]), torque_max=np.array([1.0]),
        groups=["arm"],
    )
    cfg = TrajectoryOptConfig()
    _, _, vel_out, acc_out, _, audit = enforce_physical_constraints(
        np.zeros((len(dof), 3)), np.tile([0, 0, 0, 1], (len(dof), 1)),
        dof, vel, acc, 1 / dt, limits, cfg,
    )

    assert audit["peak_vel_ratio"] == pytest.approx(np.max(np.abs(vel_out)) / limits.vel_max[0])
    assert audit["peak_acc_ratio"] == pytest.approx(np.max(np.abs(acc_out)) / limits.acc_max[0])
    result = summarize_physical_feasibility(audit, cfg)
    assert result["status"] == "failed"
    assert set(result["violations"]) == {"joint_velocity", "joint_acceleration"}
    assert "self_collision" in result["unchecked"]

    limits_only = TrajectoryOptConfig(enforce_velocity_limits=False, enforce_acceleration_limits=False)
    assert summarize_physical_feasibility(audit, limits_only)["status"] == "incomplete"


@pytest.mark.parametrize("num_frames,input_fps", [(12, 50.0), (12, 30.0), (1, 50.0)])
def test_wxyz_optimization_preserves_base_orientation(num_frames, input_fps):
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    limits = replace(limits, mjcf_xml=None)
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
    assert np.isfinite(opt.metadata["trajectory_opt"]["keyframe_rmse_rad"])


def test_optimization_rejects_mismatched_joint_columns():
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    traj = _make_noisy_traj()
    with pytest.raises(ValueError, match="joint order"):
        optimize_robot_trajectory(
            replace(traj, joint_names=traj.joint_names[::-1]), limits, TrajectoryOptConfig(),
        )
    with pytest.raises(ValueError, match="21 joint columns"):
        optimize_robot_trajectory(
            replace(traj, joint_names=[], dof_pos=traj.dof_pos[:, :-1]), limits, TrajectoryOptConfig(),
        )


def test_bidirectional_fk_grounding_fixes_floating_and_preserves_jumps():
    """Pull floating stance soles to z=0 without altering joints while preserving jump arcs."""
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")
    t_len, fps = 60, 50.0
    dt = 1.0 / fps
    dof = np.zeros((t_len, len(limits.joint_names)), dtype=np.float64)
    dof[:, limits.joint_names.index("leg_l4_joint")] = 0.25  # knees >= min_knee_angle_rad
    dof[:, limits.joint_names.index("leg_r4_joint")] = 0.25
    dof_vel = np.zeros_like(dof)
    dof_acc = np.zeros_like(dof)
    root_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (t_len, 1))

    # 1) Floating stance (~47 mm above ground): must pull down cleanly with zero dof modification
    root_float = np.tile(np.array([0.0, 0.0, 0.85]), (t_len, 1))
    r_st, q_st, _, _, _, audit_st = enforce_physical_constraints(
        root_pos=root_float,
        root_rot_xyzw=root_rot,
        dof_pos=dof,
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        fps=fps,
        limits=limits,
        cfg=cfg,
        target_clearance_m=np.zeros(t_len, dtype=np.float64),
    )
    assert np.allclose(q_st, dof)  # 0% joint-freedom restriction
    assert audit_st["ground_penetration_frame_rate"] == 0.0
    assert audit_st["grounded_foot_float_median_mm"] < 1.0
    assert audit_st["grounded_foot_float_max_mm"] < 2.0
    assert float(np.mean(r_st[:, 2])) < float(np.mean(root_float[:, 2])) - 0.04

    # 2) Jump arc peaking at 0.25 m: apex must stay > 0.22 m while stance ends stay < 2.0 mm
    t = np.arange(t_len, dtype=np.float64) * dt
    clr = np.zeros(t_len, dtype=np.float64)
    air = (t >= 0.30) & (t <= 0.90)
    clr[air] = 0.25 * np.sin(np.pi * (t[air] - 0.30) / 0.60)
    root_jump = np.tile(np.array([0.0, 0.0, 0.76]), (t_len, 1))
    root_jump[:, 2] += clr
    r_jp, _, _, _, _, audit_jp = enforce_physical_constraints(
        root_pos=root_jump,
        root_rot_xyzw=root_rot,
        dof_pos=dof,
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        fps=fps,
        limits=limits,
        cfg=cfg,
        target_clearance_m=clr,
    )
    apex = int(np.argmax(clr))
    assert float(r_jp[apex, 2] - np.min(r_jp[:, 2])) > 0.22
    assert audit_jp["ground_penetration_frame_rate"] == 0.0
    assert audit_jp["grounded_foot_float_max_mm"] < 2.0
    assert audit_jp["max_airborne_clearance_mm"] > 240.0


def test_multiturn_root_rot_smoothing_has_no_180_flip():
    """Continuous 4-turn pirouette must stay upright without +/-pi SO(3) flips."""
    from scipy.spatial.transform import Rotation as R

    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    limits = replace(limits, mjcf_xml=None)
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")

    t_len, fps = 180, 30.0
    t = np.arange(t_len, dtype=np.float64) / fps
    yaw = np.linspace(0.0, 8.0 * np.pi, t_len)
    pitch = np.radians(10.0) * np.sin(2.0 * np.pi * 0.5 * t)
    roll = np.radians(8.0) * np.cos(2.0 * np.pi * 0.5 * t)
    r_in = R.from_euler("zyx", np.column_stack([yaw, pitch, roll]))

    dof = np.zeros((t_len, len(limits.joint_names)), dtype=np.float64)
    dof[:, 4] = 0.25
    dof[:, 10] = 0.25
    traj = RobotTrajectoryData(
        robot_name="roban_s17",
        fps=fps,
        root_pos=np.tile([0.0, 0.0, 0.77], (t_len, 1)),
        root_rot=r_in.as_quat(),
        dof_pos=dof,
        joint_names=limits.joint_names,
        quat_order="xyzw",
    )
    opt = optimize_robot_trajectory(traj, limits=limits, cfg=cfg)
    r_opt = R.from_quat(opt.root_rot)
    t_out = np.linspace(0.0, 1.0, opt.root_rot.shape[0])
    idx_nn = np.round(t_out * (t_len - 1)).astype(int)
    err_deg = np.degrees(np.linalg.norm((r_in[idx_nn].inv() * r_opt).as_rotvec(), axis=1))
    e_opt = r_opt.as_euler("zyx", degrees=True)
    assert float(np.max(err_deg)) < 10.0
    assert float(np.max(np.abs(e_opt[:, 1]))) < 20.0
    assert float(np.max(np.abs(e_opt[:, 2]))) < 20.0


def test_self_collision_resolution_eliminates_penetration_and_keeps_kinematic_limits():
    """Crossed legs entering self-collision must be resolved to 0% collision with status=passed."""
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_trajectory_opt_config("config/robots/roban_s17/trajectory_opt_roban_s17.yaml")
    t_len, fps = 40, 50.0
    dt = 1.0 / fps
    dof = np.zeros((t_len, len(limits.joint_names)), dtype=np.float64)
    dof[:, 4] = 0.25
    dof[:, 10] = 0.25
    # Strongly adduct both hips inward in mid-clip to force leg-leg self-collision
    bump = np.exp(-0.5 * ((np.arange(t_len) - 20.0) / 4.0) ** 2)
    l2 = limits.joint_names.index("leg_l2_joint")
    r2 = limits.joint_names.index("leg_r2_joint")
    dof[:, l2] = -0.35 * bump
    dof[:, r2] = 0.35 * bump

    dof_vel = np.gradient(dof, dt, axis=0)
    dof_acc = np.gradient(dof_vel, dt, axis=0)
    root_pos = np.tile(np.array([0.0, 0.0, 0.77]), (t_len, 1))
    root_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (t_len, 1))

    _, _, _, _, _, audit = enforce_physical_constraints(
        root_pos=root_pos,
        root_rot_xyzw=root_rot,
        dof_pos=dof,
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        fps=fps,
        limits=limits,
        cfg=cfg,
    )
    assert audit["self_collision_frame_rate"] == 0.0
    assert audit["vel_limit_violation_rate"] == 0.0
    assert audit["acc_limit_violation_rate"] == 0.0
    assert summarize_physical_feasibility(audit, cfg)["status"] == "passed"


def test_unknown_optimization_method_rejected_and_config_defaults_preserved(tmp_path):
    limits = replace(load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml"), mjcf_xml=None)
    traj = _make_noisy_traj(t_len=20, fps=30.0)
    with pytest.raises(ValueError, match="Unsupported trajectory_opt method"):
        optimize_robot_trajectory(traj, limits=limits, cfg=TrajectoryOptConfig(method="min_jerk_qp"))

    cfg_file = tmp_path / "opt.yaml"
    cfg_file.write_text(
        "trajectory_opt:\n"
        "  weights:\n"
        "    posture_tracking:\n"
        "      root_rot: 3.5\n",
        encoding="utf-8",
    )
    loaded = load_trajectory_opt_config(cfg_file)
    assert loaded.group_weights["root_rot"] == pytest.approx(3.5)
    assert loaded.feature_joints == TrajectoryOptConfig().feature_joints
