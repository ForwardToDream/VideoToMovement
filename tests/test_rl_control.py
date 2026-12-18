"""Tests for config-driven OpenLET SONIC whole-body tracking controller and CSV I/O."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from video_to_movement.common import RobotTrajectoryData, load_robot_config, save_human_motion
from video_to_movement.common.schemas import HumanMotionData
from video_to_movement.control import (
    SonicMotionTrackingController,
    build_sonic_motion_clip,
    load_control_config,
    load_sonic_csv,
    save_sonic_csv,
)
from video_to_movement.evaluation import compute_rl_execution_metrics
from video_to_movement.pipeline import runner
from video_to_movement.simulation import run_physics_rollout

ROBOT_CFG = Path("config/robots/roban_s17/robot_roban_s17.yaml")
CTRL_CFG = Path("config/robots/roban_s17/control_roban_s17.yaml")
OFFICIAL_SONIC_ONNX = Path("data/checkpoints/leju_roban_s17_sonic/sonic_1104_54500.onnx")
OFFICIAL_WALK_CSV = Path("data/checkpoints/leju_roban_s17_sonic/walk_v03_sonic_50fps.csv")


def _make_standing_traj(t_len: int = 30, fps: float = 50.0) -> RobotTrajectoryData:
    robot = load_robot_config(ROBOT_CFG)
    names = list(robot.xml_order or ())
    stand_q = np.array([robot.default_standing_dof_pos.get(n, 0.0) for n in names], dtype=np.float64)
    dof = np.tile(stand_q, (t_len, 1))
    root_pos = np.tile(np.array([0.0, 0.0, 0.742]), (t_len, 1))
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


def test_sonic_config_loads_all_robot_specific_parameters():
    ctrl_cfg = load_control_config(CTRL_CFG, ROBOT_CFG)
    sonic = ctrl_cfg.rl_tracker.sonic
    assert ctrl_cfg.sim_dt == pytest.approx(0.001)
    assert ctrl_cfg.control_dt == pytest.approx(0.001)
    assert len(ctrl_cfg.joint_names_xml) == 21
    assert len(sonic.policy_joint_order) == 21
    assert sonic.policy_joint_order[0] == "waist_yaw_joint"
    assert sonic.joint_direction_by_joint["waist_yaw_joint"] == pytest.approx(-1.0)
    assert sonic.action_scale == pytest.approx(0.5)
    assert sonic.history_length == 10
    assert sonic.future_steps == tuple(range(11))
    assert sonic.standing_ramps.enabled is True
    assert sonic.csv_export_enabled is True
    assert ctrl_cfg.kinodynamic_geometry is not None
    assert len(ctrl_cfg.default_standing_dof_pos_xml) == 21


def test_sonic_imu_gyro_matches_mujoco_body_gyro_sensor():
    """Verify _read_imu_state() matches MuJoCo XML BodyGyro & BodyQuat sensors bit-for-bit."""
    if not OFFICIAL_SONIC_ONNX.is_file():
        pytest.skip("Official SONIC ONNX checkpoint not present locally")
    ctrl_cfg = load_control_config(CTRL_CFG, ROBOT_CFG)
    ctrl = SonicMotionTrackingController.from_checkpoint(OFFICIAL_SONIC_ONNX, ctrl_cfg)

    model = mj.MjModel.from_xml_path(str(ctrl_cfg.mjcf_xml))
    data = mj.MjData(model)
    data.qpos[0:3] = [0.1, -0.2, 0.76]
    data.qpos[3:7] = [0.9659258, 0.0, 0.0, 0.2588190]  # 30 deg yaw
    data.qpos[7 + 12] = 0.35  # waist_yaw_joint
    data.qvel[0:3] = [0.2, -0.1, 0.05]
    data.qvel[3:6] = [0.3, -0.4, 0.5]
    data.qvel[6 + 12] = -0.8  # waist angular velocity
    mj.mj_forward(model, data)

    imu_quat, imu_gyro = ctrl._read_imu_state(data.qpos.copy(), data.qvel.copy())

    gyro_sid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR, "BodyGyro")
    quat_sid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR, "BodyQuat")
    sensor_gyro = data.sensordata[model.sensor_adr[gyro_sid] : model.sensor_adr[gyro_sid] + 3]
    sensor_quat = data.sensordata[model.sensor_adr[quat_sid] : model.sensor_adr[quat_sid] + 4]
    if np.dot(imu_quat, sensor_quat) < 0.0:
        sensor_quat = -sensor_quat

    np.testing.assert_allclose(imu_gyro, sensor_gyro, atol=1e-10)
    np.testing.assert_allclose(imu_quat, sensor_quat, atol=1e-10)


def test_sonic_build_clip_and_csv_roundtrip(tmp_path):
    ctrl_cfg = load_control_config(CTRL_CFG, ROBOT_CFG)
    traj = _make_standing_traj(t_len=20, fps=50.0)
    # Rotate waist_yaw_joint by +0.4 rad -> torso quat yaw should be +0.4 rad, policy waist = -0.4 rad
    w_idx = traj.joint_names.index("waist_yaw_joint")
    traj.dof_pos[:, w_idx] = 0.4

    clip_plain = build_sonic_motion_clip(traj, ctrl_cfg, name="plain", add_standing_ramps=False)
    assert clip_plain.num_frames == 20
    assert clip_plain.num_dof == 21
    np.testing.assert_allclose(clip_plain.joint_pos[:, 0], -0.4, atol=1e-9)
    # Torso quat yaw == +0.4 rad
    expected_q = np.array([np.cos(0.2), 0.0, 0.0, np.sin(0.2)])
    np.testing.assert_allclose(clip_plain.body_quat[0], expected_q, atol=1e-9)

    clip_ramped = build_sonic_motion_clip(traj, ctrl_cfg, name="ramped", add_standing_ramps=True)
    assert clip_ramped.num_frames > clip_plain.num_frames + 80
    np.testing.assert_allclose(clip_ramped.joint_vel[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(clip_ramped.joint_vel[-1], 0.0, atol=1e-12)

    csv_path = save_sonic_csv(clip_ramped, tmp_path / "motion.csv")
    reloaded = load_sonic_csv(csv_path, fps=50.0)
    assert reloaded.num_frames == clip_ramped.num_frames
    np.testing.assert_allclose(reloaded.body_pos, clip_ramped.body_pos, atol=1e-6)
    np.testing.assert_allclose(reloaded.body_quat, clip_ramped.body_quat, atol=1e-6)
    np.testing.assert_allclose(reloaded.joint_pos, clip_ramped.joint_pos, atol=1e-6)
    np.testing.assert_allclose(reloaded.joint_vel, clip_ramped.joint_vel, atol=1e-6)


def test_sonic_controller_tracks_official_walk_csv_zero_fall():
    """Run official OpenLET SONIC ONNX on official walk_v03_sonic_50fps.csv (first 100 frames)."""
    if not OFFICIAL_SONIC_ONNX.is_file() or not OFFICIAL_WALK_CSV.is_file():
        pytest.skip("Official OpenLET SONIC assets not present locally")

    ctrl_cfg = load_control_config(CTRL_CFG, ROBOT_CFG)
    ctrl = SonicMotionTrackingController.from_checkpoint(OFFICIAL_SONIC_ONNX, ctrl_cfg)
    full_clip = load_sonic_csv(OFFICIAL_WALK_CSV, fps=50.0)
    t_len = min(100, full_clip.num_frames)
    clip = replace(
        full_clip,
        body_pos=full_clip.body_pos[:t_len].copy(),
        body_quat=full_clip.body_quat[:t_len].copy(),
        joint_pos=full_clip.joint_pos[:t_len].copy(),
        joint_vel=full_clip.joint_vel[:t_len].copy(),
    )
    ctrl.reset_clip(clip)

    # Convert clip back to OpenLET XML order for run_physics_rollout initialization & evaluation
    pol_names = list(ctrl_cfg.rl_tracker.sonic.policy_joint_order)
    xml_names = list(ctrl_cfg.joint_names_xml)
    pol_to_xml = np.array([pol_names.index(n) for n in xml_names], dtype=np.int64)
    j_dir = np.array(
        [float(ctrl_cfg.rl_tracker.sonic.joint_direction_by_joint.get(n, 1.0)) for n in pol_names],
        dtype=np.float64,
    )
    dof_xml = (clip.joint_pos * j_dir[None, :])[:, pol_to_xml]
    vel_xml = (clip.joint_vel * j_dir[None, :])[:, pol_to_xml]
    # Pelvis quat = torso quat * R_z(-q_waist_sim)
    w_idx = xml_names.index("waist_yaw_joint")
    root_rot_xyzw = np.zeros((t_len, 4), dtype=np.float64)
    for t in range(t_len):
        qt = clip.body_quat[t]
        qw_half = -0.5 * float(dof_xml[t, w_idx])
        qz = np.array([np.cos(qw_half), 0.0, 0.0, np.sin(qw_half)])
        qp = np.array([
            qt[0] * qz[0] - qt[3] * qz[3],
            qt[1] * qz[0] + qt[2] * qz[3],
            qt[2] * qz[0] - qt[1] * qz[3],
            qt[3] * qz[0] + qt[0] * qz[3],
        ])
        qp /= np.linalg.norm(qp)
        root_rot_xyzw[t] = [qp[1], qp[2], qp[3], qp[0]]

    ref_traj = RobotTrajectoryData(
        robot_name="roban_s17",
        fps=50.0,
        root_pos=clip.body_pos.copy(),
        root_rot=root_rot_xyzw,
        dof_pos=dof_xml,
        dof_vel=vel_xml,
        joint_names=xml_names,
        quat_order="xyzw",
    )
    sonic_cfg = ctrl_cfg.rl_tracker.sonic
    actions: list[np.ndarray] = []

    def _state_ctrl(qpos, qvel, frame_idx, update_policy=True):
        tau, sat = ctrl.compute_torques_from_state(qpos, qvel, frame_idx, update_policy=update_policy)
        if update_policy:
            actions.append(ctrl.last_action)
        return tau, sat

    res = run_physics_rollout(
        ref_traj,
        ctrl_cfg.mjcf_xml,
        state_ctrl_fn=_state_ctrl,
        sim_dt=ctrl_cfg.sim_dt,
        control_dt=ctrl_cfg.control_dt,
        policy_dt=1.0 / ctrl.control_freq_hz,
        fall_min_base_height_m=ctrl_cfg.fall_min_base_height_m,
        fall_max_roll_pitch_rad=ctrl_cfg.fall_max_roll_pitch_rad,
        render_preview=False,
        mode="physics_rl",
        init_qvel_from_traj=True,
        foot_bodies=ctrl_cfg.kinodynamic_geometry.foot_bodies,
        passive_joint_pd=(sonic_cfg.head_pd_kp, sonic_cfg.head_pd_kd, sonic_cfg.head_torque_limit_nm),
    )
    assert res.fell_at_step is None
    assert res.survived_steps == t_len
    assert len(actions) == t_len - 1

    robot_cfg = load_robot_config(ROBOT_CFG)
    metrics = compute_rl_execution_metrics(
        ref_traj=ref_traj,
        sim_root_pos=res.sim_root_pos,
        sim_root_rot_xyzw=res.sim_root_rot_xyzw,
        sim_dof_pos=res.sim_dof_pos,
        sim_dof_vel=res.sim_dof_vel,
        sim_com_pos=res.sim_com_pos,
        foot_pos_l=res.foot_pos_l,
        foot_pos_r=res.foot_pos_r,
        torque_saturation_rate=res.torque_saturation_rate,
        survived_steps=res.survived_steps,
        total_steps=res.total_steps,
        fell_at_step=res.fell_at_step,
        joint_groups=[str(j.get("group", "")) for j in robot_cfg.joints],
        sim_foot_contact=res.sim_foot_contact,
        actions=actions,
    )
    assert metrics["completed"] is True
    assert metrics["dof_tracking_rmse_rad"] < 0.25


def test_pipeline_requires_sonic_checkpoint_and_allows_kinematic_only(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.touch()

    def _extract(*, output_dir, artifacts, **kwargs):
        k3 = np.zeros((10, 24, 3), dtype=np.float32)
        k3[:, :, 2] = 0.9
        k3[:, 0] = [0.0, 0.0, 0.90]
        k3[:, 1] = [0.0, 0.11, 0.88]
        k3[:, 2] = [0.0, -0.11, 0.88]
        k3[:, 4] = [0.02, 0.11, 0.48]
        k3[:, 5] = [0.02, -0.11, 0.48]
        k3[:, 7] = [0.0, 0.11, 0.06]
        k3[:, 8] = [0.0, -0.11, 0.06]
        k3[:, 10] = [0.14, 0.11, 0.01]
        k3[:, 11] = [0.14, -0.11, 0.01]
        k3[:, 12] = [0.0, 0.0, 1.44]
        k3[:, 15] = [0.0, 0.0, 1.62]
        k3[:, 16] = [0.0, 0.19, 1.38]
        k3[:, 17] = [0.0, -0.19, 1.38]
        k3[:, 18] = [0.0, 0.22, 1.12]
        k3[:, 19] = [0.0, -0.22, 1.12]
        k3[:, 20] = [0.0, 0.23, 0.88]
        k3[:, 21] = [0.0, -0.23, 0.88]
        motion = HumanMotionData(
            fps=30.0,
            model_type="smpl",
            root_transl=k3[:, 0].copy(),
            global_orient=np.zeros((10, 3), dtype=np.float32),
            body_pose=np.zeros((10, 63), dtype=np.float32),
            foot_contact=np.ones((10, 2), dtype=np.float32),
            keypoints_3d=k3,
        )
        artifacts["human_motion_npz"] = save_human_motion(motion, output_dir / "motion.npz")
        return motion

    monkeypatch.setattr(runner, "extract_human_motion", _extract)

    with pytest.raises(FileNotFoundError, match="RL policy checkpoint required"):
        runner.run_pipeline(
            source,
            runs_dir=tmp_path / "runs",
            vision_store=None,
            rl_policy=tmp_path / "missing.onnx",
        )

    rep_kin = runner.run_pipeline(
        source,
        runs_dir=tmp_path / "runs",
        vision_store=None,
        enable_rl_policy=False,
    )
    assert rep_kin["physical_execution"] == {"controller": "none", "status": "skipped"}
    assert rep_kin["outputs"]["final_motion_npz"] is None
    assert rep_kin["outputs"]["sonic_motion_csv"] is None


def test_foot_contact_chatter_and_touchdown_window_metrics():
    """Verify localized chatter, touchdown slip P95, worst 0.5s window, and survived-only slicing."""
    t_len, fps = 200, 50.0  # 4.0 s
    traj = _make_standing_traj(t_len=t_len, fps=fps)
    robot_cfg = load_robot_config(ROBOT_CFG)
    joint_groups = [str(j.get("group", "")) for j in robot_cfg.joints]

    foot_l = np.zeros((t_len, 3), dtype=np.float64)
    foot_r = np.zeros((t_len, 3), dtype=np.float64)
    sim_contact = np.ones((t_len, 2), dtype=np.float32)

    # Create a deliberate 1 -> 0 -> 1 chatter (3 frames = 60 ms <= 200 ms) at t=50..52 on left foot,
    # followed by a localized 10 mm/step slip right after touchdown (t=53..60)
    sim_contact[50:53, 0] = 0.0
    for k in range(53, 61):
        foot_l[k:, 0] += 0.010

    # Inject huge fake chatter/slip AFTER fall at t=140 to verify survived_steps strictly excludes it
    sim_contact[150:153, 1] = 0.0
    foot_r[155:, 0] += 0.25

    sim_dof = traj.dof_pos.copy()
    sim_dof[53:61, 0] += np.array([0.0, 0.08, -0.06, 0.05, -0.04, 0.03, -0.02, 0.0])

    metrics = compute_rl_execution_metrics(
        ref_traj=traj,
        sim_root_pos=traj.root_pos,
        sim_root_rot_xyzw=traj.root_rot,
        sim_dof_pos=sim_dof,
        sim_dof_vel=np.zeros_like(sim_dof),
        sim_com_pos=traj.root_pos,
        foot_pos_l=foot_l,
        foot_pos_r=foot_r,
        torque_saturation_rate=0.0,
        survived_steps=140,
        total_steps=t_len,
        fell_at_step=140,
        joint_groups=joint_groups,
        sim_foot_contact=sim_contact,
    )
    assert metrics["contact_chatter_count"] == 1
    assert metrics["contact_chatter_per_min"] == pytest.approx(1.0 / (139.0 / 50.0 / 60.0), rel=1e-3)
    assert metrics["touchdown_slip_p95_m"] == pytest.approx(0.010, abs=1e-4)
    assert metrics["worst_05s_foot_slip_m"] > 0.002
    assert metrics["top3_slip_times_s"] and abs(metrics["top3_slip_times_s"][0] - 1.0) < 0.6
    assert metrics["touchdown_leg_jerk_p95_rad_s3"] > 0.0
    assert metrics["worst_05s_leg_jerk_rad_s3"] > 0.0

    # Verify ref_stance_skating_ratio catches fast sliding reference stance foot
    ref_fl = np.zeros((t_len, 3), dtype=np.float64)
    ref_fr = np.zeros((t_len, 3), dtype=np.float64)
    ref_fl[:, 0] = np.arange(t_len) * (0.50 / fps)  # 0.50 m/s > 0.20 m/s skating on left foot
    m_sk = compute_rl_execution_metrics(
        ref_traj=traj,
        sim_root_pos=traj.root_pos,
        sim_root_rot_xyzw=traj.root_rot,
        sim_dof_pos=sim_dof,
        sim_dof_vel=np.zeros_like(sim_dof),
        sim_com_pos=traj.root_pos,
        foot_pos_l=foot_l,
        foot_pos_r=foot_r,
        torque_saturation_rate=0.0,
        survived_steps=140,
        total_steps=t_len,
        fell_at_step=None,
        joint_groups=joint_groups,
        sim_foot_contact=sim_contact,
        ref_foot_pos_l=ref_fl,
        ref_foot_pos_r=ref_fr,
    )
    assert m_sk["ref_stance_skating_ratio"] == pytest.approx(0.5, abs=0.05)


def test_motion_fidelity_lower_limb_and_heading_alignment():
    """Verify lower-limb fidelity fields exist and body-frame arm error is yaw-invariant."""
    from video_to_movement.evaluation import compute_motion_fidelity

    t_len, fps = 12, 30.0
    k3 = np.zeros((t_len, 24, 3), dtype=np.float32)
    k3[:, 0] = [0.0, 0.0, 0.90]
    k3[:, 1], k3[:, 2] = [0.0, 0.11, 0.88], [0.0, -0.11, 0.88]
    k3[:, 3], k3[:, 12], k3[:, 15] = [0.0, 0.0, 1.02], [0.0, 0.0, 1.44], [0.0, 0.0, 1.62]
    k3[:, 4], k3[:, 5] = [0.04, 0.11, 0.48], [0.04, -0.11, 0.48]
    k3[:, 7], k3[:, 8] = [0.0, 0.11, 0.06], [0.0, -0.11, 0.06]
    k3[:, 10], k3[:, 11] = [0.14, 0.11, 0.01], [0.14, -0.11, 0.01]
    k3[:, 16], k3[:, 17] = [0.0, 0.19, 1.38], [0.0, -0.19, 1.38]
    k3[:, 18], k3[:, 19] = [0.0, 0.22, 1.12], [0.0, -0.22, 1.12]
    k3[:, 20], k3[:, 21] = [0.15, 0.22, 1.02], [0.15, -0.22, 1.02]
    motion = HumanMotionData(
        fps=fps,
        model_type="smpl",
        root_transl=k3[:, 0].copy(),
        global_orient=np.zeros((t_len, 3), dtype=np.float32),
        body_pose=np.zeros((t_len, 63), dtype=np.float32),
        foot_contact=np.ones((t_len, 2), dtype=np.float32),
        keypoints_3d=k3,
    )
    traj = _make_standing_traj(t_len=t_len, fps=fps)
    fid0 = compute_motion_fidelity(motion, None, traj, ROBOT_CFG)["optimized"]
    for side in ("left", "right"):
        assert fid0[side]["thigh_direction_error_deg"]["mean"] is not None
        assert fid0[side]["shin_direction_error_deg"]["mean"] is not None
        assert fid0[side]["knee_angle_error_deg"]["mean"] is not None

    # Rotate robot yaw by 120 deg without changing pose -> body-frame limb errors stay identical
    ang = np.deg2rad(120.0)
    traj_rot = replace(
        traj,
        root_rot=np.tile(np.array([0.0, 0.0, np.sin(0.5 * ang), np.cos(0.5 * ang)]), (t_len, 1)),
    )
    fid_rot = compute_motion_fidelity(motion, None, traj_rot, ROBOT_CFG)["optimized"]
    assert fid_rot["left"]["forearm_direction_error_deg"]["mean"] == pytest.approx(
        fid0["left"]["forearm_direction_error_deg"]["mean"], abs=1e-4
    )
    assert fid_rot["left"]["thigh_direction_error_deg"]["mean"] == pytest.approx(
        fid0["left"]["thigh_direction_error_deg"]["mean"], abs=1e-4
    )
    assert fid0["human_xy_rmse_m"] == pytest.approx(0.0, abs=1e-6)


def test_strict_execution_quality_gates_and_conjunctive_batch_audit():
    """Verify chatter/touchdown/human-XY gates trigger and 1 bad clip fails the entire batch."""
    from video_to_movement.control.config import ExecutionQualityThresholds
    from video_to_movement.evaluation import (
        audit_batch_quality,
        evaluate_execution_quality_gates,
        format_batch_quality_audit,
    )

    th = ExecutionQualityThresholds()
    clean_rl = {
        "dof_tracking_rmse_rad": 0.12,
        "upper_body_dof_rmse_rad": 0.10,
        "rms_jerk_rad_s3": 200.0,
        "acc_power_above_6hz_ratio": 0.08,
        "mean_foot_slip_per_step_m": 0.0005,
        "touchdown_slip_p95_m": 0.002,
        "contact_chatter_per_min": 12.0,
        "torque_saturation_rate": 0.0,
        "joint_limit_violation_rate": 0.0,
        "vel_limit_violation_rate": 0.0,
        "acc_limit_violation_rate": 0.0,
        "root_pos_err_m": 0.10,
        "root_ori_err_deg": 5.0,
    }
    clean_fid = {
        "left": {"forearm_direction_error_deg": {"mean": 9.0}},
        "right": {"forearm_direction_error_deg": {"mean": 11.0}},
        "torso_up_error_deg": {"mean": 6.0},
        "human_xy_rmse_m": 0.12,
        "root_xy_range_ratio": 0.95,
        "root_xy_vel_corr": 0.72,
    }
    res_ok = evaluate_execution_quality_gates(
        rl_metrics=clean_rl,
        human_fidelity=clean_fid,
        worst_self_collision_mm=0.0,
        fell=False,
        thresholds=th,
    )
    assert res_ok["passed"] is True
    assert res_ok["status"] == "passed"
    assert res_ok["violations"] == []

    # Single bad metric on one clip: high chatter + poor human XY tracking
    bad_rl = {**clean_rl, "contact_chatter_per_min": 85.0, "touchdown_slip_p95_m": 0.009}
    bad_fid = {**clean_fid, "human_xy_rmse_m": 0.48, "root_xy_range_ratio": 0.52, "root_xy_vel_corr": 0.18}
    res_bad = evaluate_execution_quality_gates(
        rl_metrics=bad_rl,
        human_fidelity=bad_fid,
        worst_self_collision_mm=0.0,
        fell=False,
        thresholds=th,
    )
    assert res_bad["passed"] is False
    assert res_bad["status"] == "degraded"
    assert set(res_bad["violations"]) == {
        "contact_chatter_per_min",
        "touchdown_slip_p95_m",
        "human_xy_rmse_m",
        "root_xy_range_ratio",
        "root_xy_vel_corr",
    }

    # Conjunctive batch audit: 1 failing clip out of 2 MUST fail the entire batch
    audit = audit_batch_quality(
        [
            {"clip": "good_dance", **res_ok},
            {"clip": "bad_dance", **res_bad},
        ]
    )
    assert audit["overall_passed"] is False
    assert audit["pass_rate"] == "1/2"
    assert len(audit["failed_clips"]) == 1
    assert audit["failed_clips"][0]["clip"] == "bad_dance"
    assert audit["worst_by_metric"]["contact_chatter_per_min"]["clip"] == "bad_dance"
    assert audit["worst_by_metric"]["root_xy_vel_corr"]["clip"] == "bad_dance"
    report_txt = format_batch_quality_audit(audit)
    assert "FAIL (1/2" in report_txt
    assert "bad_dance" in report_txt
    assert "contact_chatter_per_min=85" in report_txt
