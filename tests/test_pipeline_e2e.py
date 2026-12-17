"""End-to-end unit & integration tests for control, simulation, evaluation, and pipeline."""

from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from video_to_movement.common import load_robot_config, save_human_motion, save_trajectory_pkl
from video_to_movement.common.schemas import HumanMotionData, RobotTrajectoryData
from video_to_movement.control import JointPDController, load_control_config
from video_to_movement.evaluation import (
    PhysicsLimitAudit,
    compute_tracking_and_stability_metrics,
    compute_trajectory_metrics,
    compute_vision_metrics,
)
from video_to_movement.simulation import (
    launch_interactive_viewer,
    render_side_by_side_comparison,
    render_three_panel_comparison,
    run_kinematic_playback,
    run_physics_rollout,
)
from video_to_movement.simulation import __main__ as simulation_cli
from video_to_movement.trajectory_opt import load_robot_limits


def _standing_traj(t_len: int = 25, fps: float = 50.0) -> RobotTrajectoryData:
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    dof = np.zeros((t_len, 21), dtype=np.float64)
    # Slight balanced standing crouch
    dof[:, 4] = 0.25  # leg_l4_joint (knee)
    dof[:, 5] = -0.125
    dof[:, 10] = 0.25  # leg_r4_joint (knee)
    dof[:, 11] = -0.125
    root_pos = np.tile(np.array([0.0, 0.0, 0.76]), (t_len, 1))
    root_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (t_len, 1))
    return RobotTrajectoryData(
        robot_name="roban_s17",
        fps=fps,
        root_pos=root_pos,
        root_rot=root_rot,
        dof_pos=dof,
        joint_names=limits.joint_names,
        quat_order="xyzw",
        foot_contact=np.ones((t_len, 2), dtype=np.float32),
    )


def test_simulation_cli_reads_historical_motion_without_betas(tmp_path, monkeypatch):
    motion = HumanMotionData(
        fps=30.0, model_type="smpl", root_transl=np.zeros((4, 3)),
        global_orient=np.zeros((4, 3)), body_pose=np.zeros((4, 69)),
        left_hand_pose=np.ones((4, 3)), metadata={"backend": "rtmw3d"},
    )
    motion_path = save_human_motion(motion, tmp_path / "historical.npz")
    traj_path = save_trajectory_pkl(_standing_traj(), tmp_path / "optimized.pkl")
    monkeypatch.setattr(sys, "argv", [
        "simulation", "--traj", str(traj_path), "--out", str(tmp_path),
        "--source-video", str(tmp_path / "source.mp4"), "--human-motion", str(motion_path),
    ])

    def render_comparison(*, human_motion, out_path, **kwargs):
        assert human_motion.betas is None
        assert human_motion.metadata == motion.metadata
        np.testing.assert_array_equal(human_motion.left_hand_pose, motion.left_hand_pose)
        out_path.touch()
        return out_path

    monkeypatch.setattr(simulation_cli, "run_kinematic_playback", lambda **kw: SimpleNamespace(video_path="kin.mp4"))
    monkeypatch.setattr(simulation_cli, "render_three_panel_comparison", render_comparison)
    simulation_cli.main()
    assert (tmp_path / "compare_kinematic.mp4").is_file()


def test_simulation_checks_joint_order_before_playing():
    config = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    traj = _standing_traj()
    bad = replace(traj, joint_names=traj.joint_names[::-1])
    with pytest.raises(ValueError, match="joint order"):
        run_kinematic_playback(bad, config.mjcf_xml, render_preview=False)
    with pytest.raises(ValueError, match="joint order"):
        run_physics_rollout(bad, config.mjcf_xml, lambda *args: None, render_preview=False)
    with pytest.raises(ValueError, match="joint order"):
        launch_interactive_viewer(bad, config.mjcf_xml)
    legacy = run_kinematic_playback(replace(traj, joint_names=[]), config.mjcf_xml, render_preview=False)
    np.testing.assert_array_equal(legacy.sim_dof_pos, traj.dof_pos)


def test_joint_pd_controller_maps_xml_to_actuator_and_clips():
    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    pd = JointPDController(
        kp_xml=cfg.kp_xml,
        kd_xml=cfg.kd_xml,
        torque_limits_xml=cfg.torque_limits_xml,
        xml_to_actuator_indices=cfg.xml_to_actuator_indices,
        pos_min_xml=cfg.pos_min_xml,
        pos_max_xml=cfg.pos_max_xml,
    )
    q = np.zeros(21)
    qd = np.zeros(21)
    q_des = np.zeros(21)
    # Perturb waist hugely to verify xml->actuator remapping and torque clipping
    w_idx = 12  # waist_yaw_joint in OpenLET xml_order
    w_act = cfg.xml_to_actuator_indices.index(w_idx)
    q_des[w_idx] = 2.0
    ctrl, sat = pd.compute_torques(q, qd, q_des, np.zeros(21))
    assert sat[w_idx]
    assert abs(ctrl[w_act] - cfg.torque_limits_xml[w_idx]) < 1e-6


@pytest.mark.parametrize("control_dt,expected_updates", [(None, 500), (0.010, 100)])
def test_physics_and_control_clocks_track_30hz_reference(control_dt, expected_updates):
    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    updates = 0

    def control(*args):
        nonlocal updates
        updates += 1
        return np.zeros(21), np.zeros(21, dtype=bool)

    result = run_physics_rollout(
        _standing_traj(t_len=31, fps=30.0), cfg.mjcf_xml, control,
        sim_dt=0.002, control_dt=control_dt, render_preview=False,
    )
    assert result.total_steps == 31
    assert updates == expected_updates


def test_physics_rollout_frame_zero_records_initial_state_without_one_frame_lead():
    """With 1.0 m/s initial horizontal velocity in free flight, sim[k] must align with ref[k]."""
    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    t_len, fps = 5, 50.0
    traj = _standing_traj(t_len=t_len, fps=fps)
    # Place robot high in the air with 1.0 m/s constant +X velocity (no ground contact)
    traj.root_pos[:, 0] = np.arange(t_len, dtype=np.float64) / fps
    traj.root_pos[:, 2] = 2.0

    res = run_physics_rollout(
        traj,
        cfg.mjcf_xml,
        compute_ctrl_fn=lambda *a: (np.zeros(21), np.zeros(21, dtype=bool)),
        sim_dt=0.002,
        control_dt=0.002,
        render_preview=False,
        init_qvel_from_traj=True,
    )
    np.testing.assert_allclose(res.sim_root_pos[0], traj.root_pos[0], atol=1e-9)
    np.testing.assert_allclose(res.sim_root_pos[:, 0], traj.root_pos[:, 0], atol=1e-3)


@pytest.mark.parametrize("contacts", [None, np.zeros((3, 2))])
def test_support_metrics_mark_missing_or_airborne_support_unavailable(contacts):
    traj = replace(_standing_traj(t_len=3), foot_contact=contacts)
    feet = np.column_stack((np.arange(3) * 0.10, np.zeros((3, 2))))
    result = compute_tracking_and_stability_metrics(
        traj, traj.root_pos, traj.dof_pos, traj.root_pos, feet, feet, 0.0, 3, 3,
    )
    assert result["stance_transition_count"] == 0
    assert result["support_frame_count"] == 0
    assert result["mean_foot_slip_per_step_m"] is None
    assert result["mean_com_to_support_dist_m"] is None
    assert result["max_com_to_support_dist_m"] is None


def test_support_metrics_exclude_airborne_frames_and_keep_real_zero_slip():
    contacts = np.array([[1, 0], [1, 0], [0, 0], [0, 1]])
    traj = replace(_standing_traj(t_len=4), foot_contact=contacts)
    left = np.zeros((4, 3))
    right = np.tile([2.0, 0.0, 0.0], (4, 1))
    com = np.array([[0, 0, 0], [1, 0, 0], [100, 0, 0], [2, 0, 0]])
    result = compute_tracking_and_stability_metrics(
        traj, traj.root_pos, traj.dof_pos, com, left, right, 0.0, 4, 4,
    )
    assert result["stance_transition_count"] == 1
    assert result["support_frame_count"] == 3
    assert result["mean_foot_slip_per_step_m"] == 0.0
    assert result["mean_com_to_support_dist_m"] == pytest.approx(1 / 3)
    assert result["max_com_to_support_dist_m"] == 1.0


def test_mujoco_kinematic_and_physics_rollout_and_metrics(tmp_path):
    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    pd = JointPDController.from_config(cfg)
    traj = _standing_traj(t_len=25, fps=50.0)
    kin = run_kinematic_playback(traj, cfg.mjcf_xml, output_dir=tmp_path, render_preview=False)
    phys = run_physics_rollout(
        traj,
        cfg.mjcf_xml,
        compute_ctrl_fn=pd.compute_torques,
        sim_dt=cfg.sim_dt,
        control_dt=cfg.control_dt,
        output_dir=tmp_path,
        render_preview=False,
    )
    assert kin.survived_steps == 25
    assert phys.survived_steps > 0
    assert np.all(np.isfinite(phys.sim_com_pos))

    tm = compute_trajectory_metrics(traj, pos_min=cfg.pos_min_xml, pos_max=cfg.pos_max_xml)
    sm = compute_tracking_and_stability_metrics(
        traj,
        phys.sim_root_pos,
        phys.sim_dof_pos,
        phys.sim_com_pos,
        phys.foot_pos_l,
        phys.foot_pos_r,
        phys.torque_saturation_rate,
        phys.survived_steps,
        phys.total_steps,
    )
    assert tm["joint_limit_violation_rate"] == 0.0
    assert "acc_power_above_6hz_ratio" in tm
    assert 0.0 <= sm["episode_survival_ratio"] <= 1.0


def test_mujoco_video_render_and_side_by_side(tmp_path):
    import cv2

    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    traj = _standing_traj(t_len=10, fps=25.0)
    kin = run_kinematic_playback(
        traj,
        cfg.mjcf_xml,
        output_dir=tmp_path,
        render_preview=False,
        render_video=True,
        render_size=(160, 120),
    )
    assert kin.video_path is not None and kin.video_path.is_file()
    assert kin.video_path.stat().st_size > 1000

    src_mp4 = tmp_path / "src.mp4"
    writer = cv2.VideoWriter(str(src_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (120, 160))
    for _ in range(10):
        writer.write(np.full((160, 120, 3), 80, dtype=np.uint8))
    writer.release()

    cmp_mp4 = render_side_by_side_comparison(
        source_video=src_mp4,
        sim_video=kin.video_path,
        out_path=tmp_path / "compare.mp4",
        target_height=120,
    )
    assert cmp_mp4.is_file() and cmp_mp4.stat().st_size > 1000
    cap = cv2.VideoCapture(str(cmp_mp4))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    ok, frame = cap.read()
    assert ok
    assert np.max(frame[90:110, 4:40]) < 10
    assert np.mean(frame[90:110, 90:120]) > 60
    cap.release()

    kpts = np.zeros((10, 24, 3), dtype=np.float32)
    kpts[:, :, 2] = 0.9
    kpts[:, 10, 2] = 0.0
    kpts[:, 11, 2] = 0.0
    human_motion = HumanMotionData(
        fps=25.0,
        model_type="smpl",
        root_transl=np.tile([0.0, 0.0, 0.9], (10, 1)).astype(np.float32),
        global_orient=np.zeros((10, 3), dtype=np.float32),
        body_pose=np.zeros((10, 63), dtype=np.float32),
        betas=np.zeros((10,), dtype=np.float32),
        foot_contact=np.ones((10, 2), dtype=np.float32),
        keypoints_3d=kpts,
    )
    cmp3_mp4 = render_three_panel_comparison(
        source_video=src_mp4,
        human_motion=human_motion,
        sim_video=kin.video_path,
        out_path=tmp_path / "compare3.mp4",
        target_height=120,
    )
    assert cmp3_mp4.is_file() and cmp3_mp4.stat().st_size > 1000
    cap3 = cv2.VideoCapture(str(cmp3_mp4))
    assert cap3.isOpened()
    assert int(cap3.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    ok, frame = cap3.read()
    assert ok
    assert np.max(frame[90:110, 4:40]) < 10
    assert np.mean(frame[90:110, 90:120]) > 60
    cap3.release()

    vm = compute_vision_metrics(human_motion)
    assert vm["num_frames"] == 10.0
    assert "pelvis_hf_shake_x_mm" in vm
    assert "human_acc_power_above_4hz_ratio" in vm


def test_evaluation_edge_cases_survival_slicing_and_pooled_foot_slip():
    # 1-frame trajectory must not crash np.gradient
    one = _standing_traj(t_len=1, fps=50.0)
    tm1 = compute_trajectory_metrics(one)
    assert tm1["peak_joint_vel_rad_s"] == 0.0
    assert tm1["rms_jerk_rad_s3"] == 0.0

    # Post-fall frames must be excluded and foot slip pooled across all transitions
    traj = _standing_traj(t_len=5, fps=50.0)
    # Left foot has 3 stance transitions (slip=0.01 each); right foot has 1 stance transition (slip=0.05)
    # Pooled mean = (3 * 0.01 + 1 * 0.05) / 4 = 0.02 (unweighted per-foot mean would have been 0.03)
    contacts = np.array([[1, 1], [1, 1], [1, 0], [1, 0], [1, 1]], dtype=np.float32)
    traj = replace(traj, foot_contact=contacts)
    sim_dof = traj.dof_pos.copy()
    sim_dof[4] += 10.0  # post-fall garbage at step 4
    left = np.column_stack((np.arange(5) * 0.01, np.zeros((5, 2))))
    right = np.column_stack((np.array([0.0, 0.05, 0.05, 0.05, 9.9]), np.zeros((5, 2))))
    res = compute_tracking_and_stability_metrics(
        traj, traj.root_pos, sim_dof, traj.root_pos, left, right, 0.0, survived_steps=4, total_steps=5
    )
    assert res["dof_tracking_rmse_rad"] == pytest.approx(0.0)
    assert res["stance_transition_count"] == 4
    assert res["mean_foot_slip_per_step_m"] == pytest.approx(0.02)

    # Zero survived steps yields None tracking metrics rather than 0.0
    res0 = compute_tracking_and_stability_metrics(
        traj, traj.root_pos, sim_dof, traj.root_pos, left, right, 0.0, survived_steps=0, total_steps=5
    )
    assert res0["dof_tracking_rmse_rad"] is None
    assert res0["root_tracking_rmse_m"] is None


def test_simulation_edge_cases_one_frame_and_missing_foot_body(tmp_path):
    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    one = _standing_traj(t_len=1, fps=50.0)
    kin = run_kinematic_playback(
        one, cfg.mjcf_xml, output_dir=tmp_path, render_preview=False, render_video=True, transcode_h264=False
    )
    assert kin.survived_steps == 1
    assert kin.sim_dof_vel.shape == (1, 21)
    assert kin.video_path is not None and kin.video_path.is_file()

    with pytest.raises(ValueError, match="Foot body names"):
        run_kinematic_playback(
            one, cfg.mjcf_xml, render_preview=False, foot_bodies=("nonexistent_l", "nonexistent_r")
        )


def test_joint_audit_counts_each_physics_step_including_frame_boundaries():
    robot = load_robot_config("config/robots/roban_s17/robot_roban_s17.yaml")
    audit = PhysicsLimitAudit(robot)
    velocities = []

    def pulse(q, v, frame, update):
        velocities.append(v[6:27].copy())
        torque = np.zeros(21)
        if len(velocities) in (10, 11):
            torque[-1] = 20.0 if len(velocities) == 10 else -20.0
        return torque, np.zeros(21, dtype=bool)

    traj = _standing_traj(t_len=3, fps=50.0)
    traj.root_pos[:, 2] = 1.5
    res = run_physics_rollout(
        traj, robot.mjcf_xml, state_ctrl_fn=pulse, sim_dt=0.002,
        render_preview=False, observe_joints=audit.observe,
    )
    velocities.append(res.sim_dof_vel[-1])
    assert len(velocities) == 21
    acc = np.diff(velocities, axis=0) / 0.002
    bounds = np.array([j["acc_limit_rad_s2"] for j in robot.joints])
    expected = np.mean(np.abs(acc) > bounds + 1e-2)
    assert expected > 0 and audit.rates()["acc_limit_violation_rate"] == pytest.approx(expected)


def test_real_mujoco_foot_contact_detection_and_slip_evaluation():
    """Physics rollout records real MuJoCo floor contacts independent of reference contact labels."""
    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    pd = JointPDController.from_config(cfg)

    # 1) Grounded standing robot with deliberately wrong all-zero reference contact labels
    grounded = replace(_standing_traj(t_len=20, fps=50.0), foot_contact=np.zeros((20, 2), dtype=np.float32))
    res_g = run_physics_rollout(
        grounded, cfg.mjcf_xml, compute_ctrl_fn=pd.compute_torques, sim_dt=cfg.sim_dt, render_preview=False
    )
    assert res_g.sim_foot_contact is not None and res_g.sim_foot_contact.shape == (20, 2)
    assert float(np.mean(np.any(res_g.sim_foot_contact > 0.5, axis=1))) > 0.7
    replay = run_kinematic_playback(
        replace(grounded, root_pos=res_g.sim_root_pos, root_rot=res_g.sim_root_rot_xyzw,
                dof_pos=res_g.sim_dof_pos), cfg.mjcf_xml, render_preview=False
    )
    np.testing.assert_allclose(res_g.foot_pos_l, replay.foot_pos_l)
    np.testing.assert_array_equal(res_g.sim_foot_contact, replay.sim_foot_contact)

    m = compute_tracking_and_stability_metrics(
        grounded,
        res_g.sim_root_pos,
        res_g.sim_dof_pos,
        res_g.sim_com_pos,
        res_g.foot_pos_l,
        res_g.foot_pos_r,
        res_g.torque_saturation_rate,
        res_g.survived_steps,
        res_g.total_steps,
        sim_foot_contact=res_g.sim_foot_contact,
    )
    assert m["foot_contact_source"] == "simulation"
    assert m["support_frame_count"] > 10
    assert m["mean_foot_slip_per_step_m"] is not None
    assert m["foot_contact_agreement_rate"] is not None and m["foot_contact_agreement_rate"] < 0.3

    # 2) Airborne robot at z=2.0 m must report zero physical foot contact
    airborne = _standing_traj(t_len=5, fps=50.0)
    airborne.root_pos[:, 2] = 2.0
    res_a = run_physics_rollout(
        airborne, cfg.mjcf_xml, compute_ctrl_fn=pd.compute_torques, sim_dt=cfg.sim_dt, render_preview=False
    )
    assert res_a.sim_foot_contact is not None
    assert float(np.max(res_a.sim_foot_contact)) == 0.0


def test_motion_fidelity_measures_root_xy_range_ratio_and_vel_corr():
    from video_to_movement.evaluation import compute_motion_fidelity

    t_len, fps = 50, 50.0
    t = np.arange(t_len, dtype=np.float64) / fps
    k3 = np.zeros((t_len, 24, 3), dtype=np.float32)
    # Human with leg length 0.85 m walks +1.5 m along X (leg_scale = 0.725 / 0.85)
    walk_x = 1.5 * (0.5 - 0.5 * np.cos(np.pi * t / t[-1]))
    k3[:, :, 2] = 0.90
    k3[:, 0, 0] = walk_x
    k3[:, 7, 2] = 0.05
    k3[:, 8, 2] = 0.05
    k3[:, 12, 2] = 1.45
    k3[:, 3, 2] = 1.05
    k3[:, 15, 2] = 1.65
    k3[:, 16] = [0.0, 0.18, 1.38]
    k3[:, 17] = [0.0, -0.18, 1.38]
    k3[:, 18] = [0.0, 0.20, 1.12]
    k3[:, 19] = [0.0, -0.20, 1.12]
    k3[:, 20] = [0.0, 0.20, 0.88]
    k3[:, 21] = [0.0, -0.20, 0.88]
    human = HumanMotionData(
        fps=fps,
        model_type="smpl",
        root_transl=k3[:, 0].copy(),
        global_orient=np.zeros((t_len, 3), dtype=np.float32),
        body_pose=np.zeros((t_len, 63), dtype=np.float32),
        keypoints_3d=k3,
    )
    leg_scale = 0.725 / 0.85
    base = _standing_traj(t_len=t_len, fps=fps)

    exact = replace(base, root_pos=np.column_stack([walk_x * leg_scale, np.zeros(t_len), np.full(t_len, 0.77)]))
    stuck = replace(base, root_pos=np.column_stack([walk_x * leg_scale * 0.1, np.zeros(t_len), np.full(t_len, 0.77)]))
    reversed_walk = replace(base, root_pos=np.column_stack([-walk_x * leg_scale, np.zeros(t_len), np.full(t_len, 0.77)]))

    fid = compute_motion_fidelity(
        human, exact, stuck, "config/robots/roban_s17/robot_roban_s17.yaml",
        extra={"reversed": reversed_walk},
    )
    assert fid["retargeted"]["root_xy_range_ratio"] == pytest.approx(1.0, abs=0.02)
    assert fid["retargeted"]["root_xy_vel_corr"] > 0.99
    assert fid["optimized"]["root_xy_range_ratio"] == pytest.approx(0.1, abs=0.02)
    assert fid["reversed"]["root_xy_vel_corr"] < -0.99

    # Stationary human (< 0.20 m scaled span) returns None for both locomotion metrics
    k3_stat = k3.copy()
    k3_stat[:, :, 0] = 0.0
    stat_human = replace(human, root_transl=k3_stat[:, 0].copy(), keypoints_3d=k3_stat)
    fid_stat = compute_motion_fidelity(
        stat_human, None, base, "config/robots/roban_s17/robot_roban_s17.yaml"
    )
    assert fid_stat["optimized"]["root_xy_range_ratio"] is None
    assert fid_stat["optimized"]["root_xy_vel_corr"] is None


def test_sonic_ilc_monotonic_refinement_and_fall_guard():
    from video_to_movement.common import load_robot_config
    from video_to_movement.control import (
        SonicILCConfig,
        SonicILCRollout,
        add_standing_ramps_to_clip,
        build_sonic_motion_clip,
        refine_sonic_clip_ilc,
    )

    robot_cfg = load_robot_config("config/robots/roban_s17/robot_roban_s17.yaml")
    ctrl_cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    t_len, fps = 60, 50.0
    traj = _standing_traj(t_len=t_len, fps=fps)
    t = np.linspace(0.0, 1.0, t_len)
    # Add smooth arm wave, leg reference step, and forward walk
    traj.root_pos[:, 0] = 0.4 * (0.5 - 0.5 * np.cos(np.pi * t))
    arm_idx = [i for i, j in enumerate(robot_cfg.joints) if "arm" in j["group"]][0]
    leg_idx = [i for i, j in enumerate(robot_cfg.joints) if "leg" in j["group"]][0]
    traj.dof_pos[:, arm_idx] = 0.3 * np.sin(np.pi * t)
    traj.dof_pos[:, leg_idx] = 0.25 * np.sin(2.0 * np.pi * t)
    base_clip = build_sonic_motion_clip(traj, ctrl_cfg, name="unit_ilc", add_standing_ramps=False)
    ramped = add_standing_ramps_to_clip(base_clip, ctrl_cfg)
    assert ramped.num_frames > base_clip.num_frames

    pnames = list(ctrl_cfg.rl_tracker.sonic.policy_joint_order)
    xml_names = list(ctrl_cfg.joint_names_xml)
    pol_to_xml = np.array([pnames.index(n) for n in xml_names], dtype=np.int64)
    jdir = np.array(
        [float(ctrl_cfg.rl_tracker.sonic.joint_direction_by_joint.get(n, 1.0)) for n in pnames]
    )
    leg_pol_idx = pnames.index(robot_cfg.joints[leg_idx]["name"])
    phys_leg_target = 0.5 * base_clip.joint_pos[:, leg_pol_idx]

    # Synthetic closed-loop physics: arms lag at 75%, while legs slip/chatter proportionally to
    # mismatch from the physically feasible leg path `phys_leg_target`.
    def _mock_rollout(clip):
        sim_root = clip.body_pos.copy()
        sim_root[:, :2] = clip.body_pos[0, :2] + 0.85 * (clip.body_pos[:, :2] - clip.body_pos[0, :2])
        q_xml = (clip.joint_pos * jdir[None, :])[:, pol_to_xml]
        sim_dof = q_xml.copy()
        sim_dof[:, arm_idx] = 0.75 * q_xml[:, arm_idx]
        sim_dof[:, leg_idx] = phys_leg_target
        leg_mismatch = float(np.mean(np.abs(clip.joint_pos[:, leg_pol_idx] - phys_leg_target)))
        foot_l = np.zeros((t_len, 3), dtype=np.float64)
        foot_r = np.zeros((t_len, 3), dtype=np.float64)
        foot_l[:, 0] = np.cumsum(np.full(t_len, 0.04 * leg_mismatch))
        sim_contact = np.ones((t_len, 2), dtype=np.float32)
        if leg_mismatch > 0.06:
            sim_contact[20:23, 0] = 0.0  # short chatter burst when reference fights physics
        return SonicILCRollout(
            sim_root_pos=sim_root,
            sim_dof_pos=sim_dof,
            survived_steps=t_len,
            payload={"clip": clip},
            foot_pos_l=foot_l,
            foot_pos_r=foot_r,
            sim_foot_contact=sim_contact,
        )

    init_out = _mock_rollout(base_clip)
    ilc_res = refine_sonic_clip_ilc(
        ref_traj=traj,
        base_clip=base_clip,
        control_config=ctrl_cfg,
        rollout_fn=_mock_rollout,
        joint_groups_xml=[str(j.get("group", "")) for j in robot_cfg.joints],
        initial_rollout=init_out,
        ilc_cfg=SonicILCConfig(enabled=True, max_evals=4),
    )
    assert ilc_res.accepted_iters >= 1
    assert ilc_res.best_score < ilc_res.init_score

    # Fall guard: candidate rollouts that fall must never be accepted
    def _falling_rollout(clip):
        out = _mock_rollout(clip)
        return SonicILCRollout(
            sim_root_pos=out.sim_root_pos,
            sim_dof_pos=out.sim_dof_pos,
            survived_steps=t_len // 2,
            payload=out.payload,
            foot_pos_l=out.foot_pos_l,
            foot_pos_r=out.foot_pos_r,
            sim_foot_contact=out.sim_foot_contact,
        )

    guarded = refine_sonic_clip_ilc(
        ref_traj=traj,
        base_clip=base_clip,
        control_config=ctrl_cfg,
        rollout_fn=_falling_rollout,
        joint_groups_xml=[str(j.get("group", "")) for j in robot_cfg.joints],
        initial_rollout=init_out,
        ilc_cfg=SonicILCConfig(enabled=True, max_evals=2),
    )
    assert guarded.accepted_iters == 0
    assert guarded.best_score == guarded.init_score

    # Parallel wave evaluation executes compliance candidates concurrently
    batch_waves = []

    def _mock_batch(clips):
        batch_waves.append(len(clips))
        return [_mock_rollout(c) for c in clips]

    par_res = refine_sonic_clip_ilc(
        ref_traj=traj,
        base_clip=base_clip,
        control_config=ctrl_cfg,
        rollout_fn=_mock_rollout,
        batch_rollout_fn=_mock_batch,
        joint_groups_xml=[str(j.get("group", "")) for j in robot_cfg.joints],
        initial_rollout=init_out,
        ilc_cfg=SonicILCConfig(enabled=True, max_evals=4),
    )
    assert batch_waves and batch_waves[0] == 2
    assert par_res.accepted_iters >= 1
    assert par_res.best_score < par_res.init_score


def test_pipeline_reports_realtime_performance_metrics(tmp_path):
    from video_to_movement.common import save_human_motion
    from video_to_movement.pipeline import run_pipeline

    t_len, fps = 15, 30.0
    k3 = np.zeros((t_len, 24, 3), dtype=np.float32)
    k3[:, :, 2] = 0.90
    k3[:, 1, 1] = 0.09
    k3[:, 2, 1] = -0.09
    k3[:, 4] = [0.0, 0.09, 0.48]
    k3[:, 5] = [0.0, -0.09, 0.48]
    k3[:, 7] = [0.0, 0.09, 0.06]
    k3[:, 8] = [0.0, -0.09, 0.06]
    k3[:, 10] = [0.15, 0.09, 0.02]
    k3[:, 11] = [0.15, -0.09, 0.02]
    k3[:, 16] = [0.0, 0.18, 1.38]
    k3[:, 17] = [0.0, -0.18, 1.38]
    k3[:, 18] = [0.0, 0.20, 1.12]
    k3[:, 19] = [0.0, -0.20, 1.12]
    k3[:, 20] = [0.0, 0.20, 0.88]
    k3[:, 21] = [0.0, -0.20, 0.88]
    motion_file = tmp_path / "mini_motion.npz"
    save_human_motion(
        HumanMotionData(
            fps=fps,
            model_type="smpl",
            root_transl=k3[:, 0].copy(),
            global_orient=np.zeros((t_len, 3), dtype=np.float32),
            body_pose=np.zeros((t_len, 63), dtype=np.float32),
            keypoints_3d=k3,
        ),
        motion_file,
    )
    rep = run_pipeline(
        motion_path=motion_file,
        render_video=False,
        runs_dir=tmp_path / "runs",
        enable_rl_policy=False,
    )
    perf = rep["performance"]
    assert perf["motion_duration_s"] > 0.0
    assert perf["retargeting_rtf"] > 0.0
    assert perf["retargeting_fps"] > 0.0
    assert perf["optimization_rtf"] > 0.0
    assert perf["total_rtf"] > 0.0

