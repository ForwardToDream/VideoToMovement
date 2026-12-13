"""Unit & integration tests for universal ONNX RL motion tracking and pipeline integration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from video_to_movement.common import RobotTrajectoryData, load_robot_config
from video_to_movement.control import (
    RLMotionTrackingController,
    RLPolicyMeta,
    build_training_mjcf_spec,
    check_explicit_pd_stability,
    compute_rl_action_scale,
    export_trajectories_for_supermimic,
    install_rl_checkpoint,
    load_control_config,
)
from video_to_movement.simulation import run_physics_rollout
from video_to_movement.trajectory_opt import load_robot_limits


def _standing_traj(t_len: int = 20, fps: float = 50.0) -> RobotTrajectoryData:
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    dof = np.zeros((t_len, 21), dtype=np.float64)
    dof[:, 4] = 0.253073
    dof[:, 5] = -0.126536
    dof[:, 10] = 0.253073
    dof[:, 11] = -0.126536
    root_pos = np.tile(np.array([0.0, 0.0, 0.77]), (t_len, 1))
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


def _write_meta(
    path: Path,
    cfg,
    *,
    actor_obs: str = "proprio",
    history_length: int = 4,
) -> Path:
    limits = load_robot_limits("config/robots/roban_s17/robot_roban_s17.yaml")
    n = len(limits.joint_names)
    obs_dim = (6 + 3 * n) if actor_obs == "proprio" else (10 + 3 * n)
    meta = {
        "schema_version": 1,
        "format": "supermimic_gencoord_universal",
        "robot": cfg.robot,
        "joint_names": list(limits.joint_names),
        "default_joint_pos": [0.0] * n,
        "action_scale": [0.25] * n,
        "kp_xml": cfg.kp_xml.tolist(),
        "kd_xml": cfg.kd_xml.tolist(),
        "torque_limits_xml": cfg.torque_limits_xml.tolist(),
        "control_freq_hz": 50.0,
        "sim_dt": cfg.sim_dt,
        "actor_obs": actor_obs,
        "history_length": history_length,
        "obs_dim": obs_dim,
        "goal_dim": 10 * (2 * n + 6),
        "num_goal_frames": 10,
        "goal_frame_stride": 5,
        "action_dim": n,
        "onnx_file": "policy.onnx",
    }
    meta_path = path / "policy_meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    (path / "policy.onnx").write_bytes(b"stub")
    return meta_path


class _RecordingOrtSession:
    def __init__(self, action_value: float = 0.0):
        self.calls: list[np.ndarray] = []
        self._action_value = float(action_value)

    def get_inputs(self):
        return [SimpleNamespace(name="obs")]

    def get_outputs(self):
        return [SimpleNamespace(name="action")]

    def run(self, output_names, feed_dict):
        obs = np.asarray(feed_dict["obs"], dtype=np.float32)
        self.calls.append(obs.copy())
        return [np.full((1, 21), self._action_value, dtype=np.float32)]


@pytest.mark.parametrize("actor_obs,history_length", [("proprio", 4), ("rep_state", 1)])
def test_rl_controller_obs_goal_history_and_torque_mapping(
    tmp_path, monkeypatch, actor_obs, history_length
):
    import onnxruntime as ort

    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    _write_meta(tmp_path, cfg, actor_obs=actor_obs, history_length=history_length)
    recorder = _RecordingOrtSession(action_value=0.4)
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: recorder)

    ctrl = RLMotionTrackingController.from_checkpoint(tmp_path / "policy.onnx", cfg)
    traj = _standing_traj(t_len=12, fps=50.0)
    # Give frame 5 a 90 deg yaw so relative orientation rot6d is non-trivial
    yaw90_xyzw = Rotation.from_euler("z", np.pi / 2).as_quat()
    traj.root_rot[5:] = yaw90_xyzw
    ctrl.reset(traj)

    qpos = np.zeros(7 + 21, dtype=np.float64)
    qpos[:3] = [0.0, 0.0, 0.77]
    qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # identity wxyz
    qvel = np.zeros(6 + 21, dtype=np.float64)

    # First call: policy update + history seeded by repeating frame-0 sensor
    tau0, sat0 = ctrl.compute_torques_from_state(qpos, qvel, frame_idx=0, update_policy=True)
    assert tau0.shape == (21,) and sat0.shape == (21,)
    assert len(recorder.calls) == 1
    expected_dim = history_length * ctrl.meta.obs_dim + ctrl.meta.goal_dim
    assert recorder.calls[0].shape == (1, expected_dim)

    # Verify relative orientation rot6d for k=1 (frame 5: 90 deg yaw -> [[0,-1],[1,0],[0,0]])
    goal = recorder.calls[0][0, history_length * ctrl.meta.obs_dim :]
    rel_ori = goal[10 * 42 :].reshape(10, 6)
    np.testing.assert_allclose(rel_ori[0], [1, 0, 0, 1, 0, 0], atol=1e-5)
    np.testing.assert_allclose(rel_ori[1], [0, -1, 1, 0, 0, 0], atol=1e-5)

    # Second call without policy update reuses held q_des and does not call ONNX
    tau1, _ = ctrl.compute_torques_from_state(qpos, qvel, frame_idx=0, update_policy=False)
    assert len(recorder.calls) == 1
    np.testing.assert_allclose(tau1, tau0)

    # Third call with policy update feeds previous raw action (0.4) into newest history slot
    ctrl.compute_torques_from_state(qpos, qvel, frame_idx=1, update_policy=True)
    assert len(recorder.calls) == 2
    hist_flat = recorder.calls[1][0, : history_length * ctrl.meta.obs_dim]
    hist = hist_flat.reshape(history_length, ctrl.meta.obs_dim)
    np.testing.assert_allclose(hist[-1, -21:], 0.4, atol=1e-5)
    if history_length > 1:
        np.testing.assert_allclose(hist[0, -21:], 0.0, atol=1e-5)


def test_run_physics_rollout_stateful_policy_and_pd_clocks(tmp_path, monkeypatch):
    import onnxruntime as ort

    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    _write_meta(tmp_path, cfg, actor_obs="proprio", history_length=4)
    recorder = _RecordingOrtSession(action_value=0.0)
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: recorder)

    ctrl = RLMotionTrackingController.from_checkpoint(tmp_path / "policy.onnx", cfg)
    traj = _standing_traj(t_len=15, fps=50.0)
    ctrl.reset(traj)

    pd_ticks = 0
    policy_ticks = 0

    def wrapped(qpos, qvel, frame_idx, update_policy):
        nonlocal pd_ticks, policy_ticks
        pd_ticks += 1
        if update_policy:
            policy_ticks += 1
        return ctrl.compute_torques_from_state(qpos, qvel, frame_idx, update_policy)

    res = run_physics_rollout(
        traj,
        cfg.mjcf_xml,
        state_ctrl_fn=wrapped,
        sim_dt=0.002,
        control_dt=0.002,
        policy_dt=0.02,
        output_dir=tmp_path,
        render_preview=True,
        mode="physics_rl",
        artifact_prefix="sim_physics_rl",
        init_qvel_from_traj=True,
    )
    assert res.mode == "physics_rl"
    assert res.total_steps == 15
    assert policy_ticks == 14
    assert pd_ticks == 140
    assert len(recorder.calls) == 14
    assert (tmp_path / "sim_physics_rl_preview.jpg").is_file()


def test_rl_policy_meta_rejects_unknown_format(tmp_path):
    bad = tmp_path / "policy_meta.json"
    bad.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported RL policy format"):
        RLPolicyMeta.from_json(bad)


def test_rl_tracker_config_and_clean_mjcf_spec_and_export(tmp_path):
    import mujoco as mj

    robot_cfg = load_robot_config("config/robots/roban_s17/robot_roban_s17.yaml")
    ctrl_cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    rl = ctrl_cfg.rl_tracker
    assert rl.require_for_pipeline is True
    assert rl.actor_obs == "proprio"
    assert rl.history_length == 4
    assert len(rl.tracked_body_names) == 16
    assert {"hand_l_link", "hand_r_link", "toe_l6_front", "toe_r6_front"}.issubset(
        set(rl.tracked_body_names)
    )
    assert rl.reward_terms["motion_body_ori"]["std"] == pytest.approx(0.72)
    assert rl.reward_terms["action_rate_l2"]["weight"] == pytest.approx(-1.4)
    assert rl.iterations == 8001
    assert rl.execution_quality.max_dof_tracking_rmse_rad > 0.0
    assert len(rl.foot_capsules) == 3

    pd_ratios = check_explicit_pd_stability(ctrl_cfg, robot_cfg)
    assert len(pd_ratios) == 21
    assert max(pd_ratios.values()) <= 0.65

    bad_cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    bad_cfg.kd_xml[6] = 4.0  # leg_l6_joint (low-inertia ankle roll) -> explicit Euler unstable
    with pytest.raises(ValueError, match="Explicit PD damping exceeds stability limit"):
        check_explicit_pd_stability(bad_cfg, robot_cfg)

    spec = build_training_mjcf_spec(ctrl_cfg, robot_cfg)
    model = spec.compile()
    assert model.njnt == 1 + 21
    body_names = {mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)}
    assert {"hand_l_link", "hand_r_link", "toe_l6_front", "toe_r6_front"}.issubset(body_names)
    geom_types = [model.geom_type[i] for i in range(model.ngeom)]
    assert int(mj.mjtGeom.mjGEOM_CYLINDER) not in geom_types
    foot_geoms = [
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i)
        for i in range(model.ngeom)
        if (mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or "").startswith("foot_")
    ]
    assert len(foot_geoms) == 6
    # Cross the legs above the floor. Both models must detect shin and foot contacts.
    crossed = _standing_traj(t_len=1)
    crossed.root_pos[:, 2] = 1.3
    crossed.dof_pos[:] = 0
    crossed.dof_pos[:, [2, 8]] = [-0.17, 0.17]
    data = mj.MjData(model)
    data.qpos[7:] = crossed.dof_pos[0]
    mj.mj_fwdPosition(model, data)
    pairs = {frozenset(model.body(model.geom_bodyid[g]).name for g in c.geom) for c in data.contact}
    for link in (4, 6):
        assert {f"leg_l{link}_link", f"leg_r{link}_link"} in pairs
    res = run_physics_rollout(crossed, ctrl_cfg.mjcf_xml, lambda *_: None, render_preview=False)
    assert res.worst_self_collision_mm > rl.execution_quality.max_self_collision_mm
    for i in range(model.ngeom):
        gname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or ""
        if gname.startswith("foot_"):
            assert model.geom_condim[i] == 3
        else:
            assert model.geom_condim[i] == 1

    scales = compute_rl_action_scale(ctrl_cfg, robot_cfg)
    assert list(scales.keys()) == list(robot_cfg.xml_order)
    assert all(rl.action_scale_min <= v <= rl.action_scale_max for v in scales.values())

    traj = _standing_traj(t_len=8, fps=50.0)
    files = export_trajectories_for_supermimic([("demo", traj)], ctrl_cfg, robot_cfg, tmp_path / "npz")
    assert len(files) == 1
    with np.load(files[0]) as data:
        assert data["root_quat_w"].shape == (8, 4)
        assert data["joint_pos"].shape == (8, 21)
        assert data["root_ang_vel_w"].shape == (8, 3)
        assert data["joint_names"].tolist() == list(robot_cfg.xml_order)

    src_onnx = tmp_path / "src.onnx"
    src_meta = tmp_path / "src_meta.json"
    src_onnx.write_bytes(b"onnx")
    src_meta.write_text("{}", encoding="utf-8")
    dst_onnx, dst_meta = install_rl_checkpoint(src_onnx, src_meta, tmp_path / "installed" / "tracker.onnx")
    assert dst_onnx.read_bytes() == b"onnx"
    assert dst_meta.name == "tracker_meta.json" and dst_meta.read_text(encoding="utf-8") == "{}"


def test_pipeline_mandatory_rl_endpoint_and_explicit_bypass(tmp_path, monkeypatch):
    import onnxruntime as ort
    from video_to_movement.common import HumanMotionData, save_human_motion
    from video_to_movement.pipeline import runner

    motion = HumanMotionData(
        fps=50.0,
        model_type="smpl",
        root_transl=np.tile([0.0, 0.0, 0.9], (6, 1)).astype(np.float32),
        global_orient=np.zeros((6, 3), dtype=np.float32),
        body_pose=np.zeros((6, 63), dtype=np.float32),
        foot_contact=np.ones((6, 2), dtype=np.float32),
        keypoints_3d=np.zeros((6, 24, 3), dtype=np.float32),
        metadata={"backend": "sam3dbody"},
    )
    m_path = save_human_motion(motion, tmp_path / "clip" / "motion.npz")
    traj = _standing_traj(t_len=6, fps=50.0)
    traj.metadata["physical_feasibility"] = {"status": "passed", "violations": [], "unchecked": []}

    monkeypatch.setattr(runner, "retarget_human_motion", lambda **kw: traj)
    monkeypatch.setattr(runner, "optimize_trajectory", lambda **kw: traj)

    # 1) Missing explicit policy fails loudly
    with pytest.raises(FileNotFoundError, match="RL policy checkpoint required"):
        runner.run_pipeline(
            motion_path=m_path,
            runs_dir=tmp_path / "runs",
            experiment="rl_missing",
            rl_policy=tmp_path / "missing.onnx",
        )

    # 2) Valid RL policy executes and writes final physical_motion.npz/.pkl + physical_execution
    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    _write_meta(tmp_path / "ckpt", cfg) if (tmp_path / "ckpt").mkdir() is None else None
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: _RecordingOrtSession(0.0))
    ok = runner.run_pipeline(
        motion_path=m_path,
        runs_dir=tmp_path / "runs",
        experiment="rl_ok",
        render_video=True,
        rl_policy=tmp_path / "ckpt" / "policy.onnx",
    )
    run_dir = Path(ok["run_dir"])
    assert ok["physical_execution"]["controller"] == "rl_tracker"
    assert ok["physical_execution"]["status"] in {"passed", "degraded", "failed_fall"}
    assert "upper_body_dof_rmse_rad" in ok["physical_execution"]
    assert "rms_jerk_rad_s3" in ok["physical_execution"]
    assert "acc_power_above_6hz_ratio" in ok["physical_execution"]
    assert isinstance(ok["physical_execution"]["quality_violations"], list)
    assert (run_dir / ok["outputs"]["final_motion_npz"]).is_file()
    assert (run_dir / ok["outputs"]["final_motion_pkl"]).is_file()
    assert (run_dir / ok["outputs"]["sim_preview"]).is_file()
    assert (run_dir / ok["outputs"]["comparison_video"]).is_file()
    sim_files = sorted(p.name for p in (run_dir / "simulation").iterdir())
    assert sim_files == [
        "comparison.mp4",
        "physical_motion.npz",
        "physical_motion.pkl",
        "sim_physics_rl_preview.jpg",
    ]

    # 3) Explicit bypass (--allow-kinematic-only / enable_rl_policy=False) marks skipped
    skipped = runner.run_pipeline(
        motion_path=m_path,
        runs_dir=tmp_path / "runs",
        experiment="rl_skip",
        render_video=True,
        enable_rl_policy=False,
    )
    assert skipped["physical_execution"] == {"controller": "none", "status": "skipped"}
    assert skipped["outputs"]["final_motion_npz"] is None
    assert (Path(skipped["run_dir"]) / skipped["outputs"]["comparison_video"]).is_file()
    assert sorted(p.name for p in (Path(skipped["run_dir"]) / "simulation").iterdir()) == [
        "comparison.mp4",
        "sim_kinematic_preview.jpg",
    ]


def test_collect_rl_runs_ledger_dynamic_clips(tmp_path):
    import csv
    from video_to_movement.pipeline import collect_rl_runs_ledger

    run = tmp_path / "run_demo"
    run.mkdir()
    (run / "completed.json").write_text(
        json.dumps({"iterations": 8001, "transitions": 4096512, "peak_torch_bytes": 1024**3}),
        encoding="utf-8",
    )
    (run / "input.json").write_text(
        json.dumps({
            "robot": "roban_s17",
            "num_envs": 512,
            "runner_cfg": {"policy": {"horizon": 16}, "actor_obs": "proprio", "history_length": 4},
            "reward_terms": {"action_rate_l2": {"weight": -1.4}, "motion_body_pos": {"weight": 3.0}},
        }),
        encoding="utf-8",
    )
    (run / "test.json").write_text(
        json.dumps({"success": 14, "total_windows": 15, "mean_s": 2.92, "mean_joint_rmse_rad": 0.43}),
        encoding="utf-8",
    )
    (run / "cpu_mujoco_test.json").write_text(
        json.dumps({
            "success": 14,
            "total_windows": 15,
            "mean_s": 2.99,
            "mean_joint_rmse_rad": 0.434,
            "mean_upper_body_rmse_rad": 0.446,
            "mean_rms_jerk_rad_s3": 2427.4,
            "mean_acc_power_above_6hz_ratio": 0.511,
            "mean_action_da_rms": 0.1021,
            "mean_foot_slip_per_step_m": 0.0051,
            "mean_torque_saturation_rate": 0.0001,
            "full": [{
                "clip": "custom-dance",
                "duration_s": 10.0,
                "survived_s": 10.0,
                "completed": True,
                "episode_survival_ratio": 1.0,
                "joint_rmse_rad": 0.25,
                "upper_body_rmse_rad": 0.20,
                "leg_rmse_rad": 0.28,
                "root_pos_err_m": 0.08,
                "rms_jerk_rad_s3": 1100.0,
                "ref_rms_jerk_rad_s3": 450.0,
                "leg_rms_jerk_rad_s3": 1400.0,
                "upper_rms_jerk_rad_s3": 500.0,
                "acc_power_above_6hz_ratio": 0.38,
                "action_da_rms": 0.07,
                "mean_foot_slip_per_step_m": 0.002,
                "torque_saturation_rate": 0.0,
                "forearm_err_l_deg": 9.5,
                "forearm_err_r_deg": 10.2,
            }],
        }),
        encoding="utf-8",
    )

    j_path, c_path, count = collect_rl_runs_ledger(tmp_path)
    assert count == 1 and j_path.is_file() and c_path.is_file()
    rows = list(csv.DictReader(c_path.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["run_name"] == "run_demo"
    assert rows[0]["custom_dance_ok"] == "True"
    assert float(rows[0]["custom_dance_fa_l_deg"]) == pytest.approx(9.5)


def test_rl_controller_and_trainer_edge_cases(tmp_path, monkeypatch):
    from dataclasses import replace
    import onnxruntime as ort

    robot_cfg = load_robot_config("config/robots/roban_s17/robot_roban_s17.yaml")
    ctrl_cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    _write_meta(tmp_path, ctrl_cfg)
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: _RecordingOrtSession(0.0))

    # Mismatched sim_dt rejected at load
    bad_dt_cfg = replace(ctrl_cfg, sim_dt=0.005)
    with pytest.raises(ValueError, match="sim_dt"):
        RLMotionTrackingController.from_checkpoint(tmp_path / "policy.onnx", bad_dt_cfg)

    # Mismatched trajectory fps rejected at reset
    ctrl = RLMotionTrackingController.from_checkpoint(tmp_path / "policy.onnx", ctrl_cfg)
    with pytest.raises(ValueError, match="fps"):
        ctrl.reset(_standing_traj(t_len=6, fps=30.0))

    # build_training_mjcf_spec handles pose_landmarks=None
    spec = build_training_mjcf_spec(ctrl_cfg, replace(robot_cfg, pose_landmarks=None))
    assert spec.compile().njnt == 1 + 21

    # 1-frame export succeeds with zero velocities
    one_frame = _standing_traj(t_len=1, fps=50.0)
    out_files = export_trajectories_for_supermimic(
        [("one", one_frame)], ctrl_cfg, robot_cfg, tmp_path / "one_npz"
    )
    with np.load(out_files[0]) as data:
        assert data["root_pos_w"].shape == (1, 3)
        np.testing.assert_allclose(data["root_lin_vel_w"], 0.0)


def test_rl_ledger_empty_zero_forearm_and_no_runpy_warning(tmp_path):
    import csv
    import subprocess
    import sys
    from video_to_movement.pipeline import collect_rl_runs_ledger

    # 1) Empty directory still writes JSON + header-only CSV
    empty_dir = tmp_path / "empty_runs"
    empty_dir.mkdir()
    j_empty, c_empty, cnt = collect_rl_runs_ledger(empty_dir)
    assert cnt == 0 and j_empty.is_file() and c_empty.is_file()
    assert list(csv.DictReader(c_empty.open(encoding="utf-8"))) == []

    # 2) Zero forearm error preserved (not dropped as falsy) & colliding clip prefixes disambiguated
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "completed.json").write_text(json.dumps({"iterations": 100}), encoding="utf-8")
    (run / "input.json").write_text(json.dumps({"robot": "roban_s17"}), encoding="utf-8")
    (run / "cpu_mujoco_test.json").write_text(
        json.dumps({
            "success": 0,
            "total_windows": 1,
            "mean_s": 0.0,
            "mean_joint_rmse_rad": None,
            "full": [
                {"clip": "a-b", "completed": True, "forearm_err_l_deg": 0.0, "forearm_err_r_deg": 1.5},
                {"clip": "a_b", "completed": False, "forearm_err_l_deg": 2.0, "forearm_err_r_deg": None},
            ],
        }),
        encoding="utf-8",
    )
    _, c_path, cnt2 = collect_rl_runs_ledger(tmp_path / "runs")
    assert cnt2 == 1
    rows = list(csv.DictReader(c_path.open(encoding="utf-8")))
    assert float(rows[0]["a_b_fa_l_deg"]) == pytest.approx(0.0)
    assert float(rows[0]["a_b_2_fa_l_deg"]) == pytest.approx(2.0)

    # 3) python -m video_to_movement.pipeline.rl_eval emits zero RuntimeWarning
    proc = subprocess.run(
        [sys.executable, "-m", "video_to_movement.pipeline.rl_eval", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RuntimeWarning" not in proc.stderr


def test_slice_robot_trajectory_and_post_fall_metric_invariance(tmp_path, monkeypatch):
    import onnxruntime as ort
    from dataclasses import replace
    from video_to_movement.common import slice_robot_trajectory, validate_robot_trajectory
    from video_to_movement.evaluation import compute_trajectory_metrics
    from video_to_movement.pipeline.rl_eval import _rollout_eval

    # 1) slice_robot_trajectory slices dof_acc & com_pos consistently so window spectra differ
    t_len, fps = 100, 50.0
    traj = _standing_traj(t_len=t_len, fps=fps)
    t = np.arange(t_len, dtype=np.float64) / fps
    dof_acc = np.zeros_like(traj.dof_pos)
    dof_acc[:50, 0] = np.sin(2.0 * np.pi * 1.0 * t[:50])   # low-freq first half (<6Hz)
    dof_acc[50:, 0] = np.sin(2.0 * np.pi * 12.0 * t[50:])  # high-freq second half (>6Hz)
    traj = replace(traj, dof_vel=np.zeros_like(traj.dof_pos), dof_acc=dof_acc, com_pos=traj.root_pos.copy())

    w1 = slice_robot_trajectory(traj, 0, 50)
    w2 = slice_robot_trajectory(traj, 50, 100)
    validate_robot_trajectory(w1)
    validate_robot_trajectory(w2)
    assert w1.dof_acc.shape == (50, 21) and w1.com_pos.shape == (50, 3)
    m1 = compute_trajectory_metrics(w1)
    m2 = compute_trajectory_metrics(w2)
    assert m1["acc_power_above_6hz_ratio"] < 0.1
    assert m2["acc_power_above_6hz_ratio"] > 0.8

    # 2) Post-fall tail length must not change ANY survived RL quality metric (incl. action_da & torque_sat)
    robot_cfg = load_robot_config("config/robots/roban_s17/robot_roban_s17.yaml")
    ctrl_cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    _write_meta(tmp_path, ctrl_cfg)

    class _AlternatingActionSession:
        def __init__(self):
            self.step = 0

        def get_inputs(self):
            return [SimpleNamespace(name="obs")]

        def get_outputs(self):
            return [SimpleNamespace(name="action")]

        def run(self, output_names, feed_dict):
            # Force large alternating actions that trigger fall and vary action_da after fall
            val = 12.0 if (self.step % 2 == 0) else -12.0
            self.step += 1
            return [np.full((1, 21), val, dtype=np.float32)]

    # Use a low tilt threshold so the robot deterministically falls early within 60 frames
    strict_cfg = replace(ctrl_cfg, fall_max_roll_pitch_rad=0.05)
    long_traj = _standing_traj(t_len=80, fps=50.0)
    short_traj = slice_robot_trajectory(long_traj, 0, 45)

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: _AlternatingActionSession())
    ctrl_long = RLMotionTrackingController.from_checkpoint(tmp_path / "policy.onnx", strict_cfg)
    res_long, stats_long = _rollout_eval(ctrl_long, strict_cfg, robot_cfg, long_traj)

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: _AlternatingActionSession())
    ctrl_short = RLMotionTrackingController.from_checkpoint(tmp_path / "policy.onnx", strict_cfg)
    res_short, stats_short = _rollout_eval(ctrl_short, strict_cfg, robot_cfg, short_traj)

    assert res_long.fell_at_step is not None and res_long.fell_at_step < 40
    assert res_long.survived_steps == res_short.survived_steps
    for key in (
        "joint_limit_violation_rate",
        "vel_limit_violation_rate",
        "acc_limit_violation_rate",
        "worst_self_collision_mm",
        "survived_s",
        "joint_rmse_rad",
        "upper_body_rmse_rad",
        "leg_rmse_rad",
        "root_pos_err_m",
        "rms_jerk_rad_s3",
        "acc_power_above_6hz_ratio",
        "action_da_rms",
        "torque_saturation_rate",
        "mean_foot_slip_per_step_m",
    ):
        assert stats_long[key] == pytest.approx(stats_short[key]), f"Post-fall contamination in {key}"


def test_rl_training_archive_is_self_contained_and_reproducible(tmp_path, monkeypatch):
    import onnxruntime as ort
    from video_to_movement.common import HumanMotionData, save_human_motion, save_trajectory_pkl
    from video_to_movement.control import (
        MotionDatasetEntry,
        archive_rl_dataset_snapshot,
        load_archived_rl_configs,
        load_motion_dataset_from_archive,
    )
    from video_to_movement.pipeline import evaluate_rl_run_cpu

    robot_yaml = Path("config/robots/roban_s17/robot_roban_s17.yaml")
    ctrl_yaml = Path("config/robots/roban_s17/control_roban_s17.yaml")
    robot_cfg = load_robot_config(robot_yaml)
    ctrl_cfg = load_control_config(ctrl_yaml, robot_yaml)

    # Create original source files in a temporary directory that will later be deleted
    ext_dir = tmp_path / "external_runs"
    traj = _standing_traj(t_len=20, fps=50.0)
    traj_path = save_trajectory_pkl(traj, ext_dir / "clip_a" / "trajectory_opt" / "optimized.pkl")
    human = HumanMotionData(
        fps=50.0,
        model_type="smpl",
        root_transl=np.tile([0.0, 0.0, 0.9], (20, 1)).astype(np.float32),
        global_orient=np.zeros((20, 3), dtype=np.float32),
        body_pose=np.zeros((20, 63), dtype=np.float32),
        foot_contact=np.ones((20, 2), dtype=np.float32),
        keypoints_3d=np.zeros((20, 24, 3), dtype=np.float32),
    )
    vis_path = save_human_motion(human, ext_dir / "clip_a" / "vision" / "motion.npz")

    run_dir = tmp_path / "rl_runs" / "run_self_contained"
    run_dir.mkdir(parents=True)
    entry = MotionDatasetEntry(
        name="clip_a",
        source="demo",
        split="test",
        trajectory_path=traj_path,
        trajectory=traj,
        vision_motion_path=vis_path,
    )
    archive_info = archive_rl_dataset_snapshot(
        [entry], run_dir, robot_cfg_path=robot_yaml, control_cfg_path=ctrl_yaml
    )

    # Record custom historical PD gains in input.json & policy_meta.json
    custom_kp = (ctrl_cfg.kp_xml * 0.85).tolist()
    custom_kd = (ctrl_cfg.kd_xml * 0.90).tolist()
    (run_dir / "input.json").write_text(
        json.dumps({
            "robot": ctrl_cfg.robot,
            "batch": str(ext_dir / "deleted_batch.json"),
            **archive_info,
            "split": {"clip_a": "test"},
            "kp_xml": custom_kp,
            "kd_xml": custom_kd,
            "sim_dt": ctrl_cfg.sim_dt,
            "solver_iters": 17,
        }),
        encoding="utf-8",
    )
    _write_meta(run_dir, ctrl_cfg)

    # Delete external runs AND relocate run_dir into an isolated cwd with no reference/ or config/
    import shutil
    shutil.rmtree(ext_dir)
    assert not traj_path.exists()

    isolated_cwd = tmp_path / "isolated_machine"
    isolated_cwd.mkdir()
    relocated = isolated_cwd / "run_self_contained"
    shutil.move(str(run_dir), str(relocated))
    monkeypatch.chdir(isolated_cwd)

    r_path, c_path, loaded_robot, loaded_ctrl = load_archived_rl_configs(
        relocated, Path("missing_robot.yaml"), Path("missing_control.yaml")
    )
    assert r_path == relocated / "config" / "robot.yaml"
    assert c_path == relocated / "config" / "control.yaml"
    assert loaded_ctrl.mjcf_xml.resolve().is_relative_to(relocated.resolve())
    assert loaded_robot.mjcf_xml == loaded_ctrl.mjcf_xml
    np.testing.assert_allclose(loaded_ctrl.kp_xml, custom_kp)
    np.testing.assert_allclose(loaded_ctrl.kd_xml, custom_kd)
    assert loaded_ctrl.rl_tracker.solver_iters == 17
    assert build_training_mjcf_spec(loaded_ctrl, loaded_robot).compile().njnt == 1 + 21

    reloaded = load_motion_dataset_from_archive(relocated, loaded_ctrl, loaded_robot)
    assert reloaded is not None and len(reloaded) == 1
    assert reloaded[0].name == "clip_a" and reloaded[0].split == "test"
    assert reloaded[0].vision_motion_path is not None and reloaded[0].vision_motion_path.is_file()

    # Full CPU re-evaluation succeeds from relocated archive with zero external repo files
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: _RecordingOrtSession(0.0))
    res = evaluate_rl_run_cpu(
        relocated,
        robot_cfg_path=Path("missing_robot.yaml"),
        control_cfg_path=Path("missing_control.yaml"),
        full_clips=True,
        window_s=0.2,
        windows_per_clip=2,
        update_ledger=False,
    )
    assert res["total_windows"] == 2
    assert len(res["full"]) == 1 and res["full"][0]["clip"] == "clip_a"

    # Tampering with frozen MJCF must fail checksum validation loudly
    loaded_ctrl.mjcf_xml.write_text(
        loaded_ctrl.mjcf_xml.read_text(encoding="utf-8") + "\n<!-- tampered -->\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Archived robot MJCF checksum mismatch"):
        load_archived_rl_configs(relocated, Path("missing_robot.yaml"), Path("missing_control.yaml"))


def test_failed_fall_does_not_export_physical_motion_and_reports_limit_violations(tmp_path, monkeypatch):
    import onnxruntime as ort
    from video_to_movement.common import HumanMotionData, load_robot_trajectory, save_human_motion
    from video_to_movement.pipeline import runner

    motion = HumanMotionData(
        fps=50.0,
        model_type="smpl",
        root_transl=np.tile([0.0, 0.0, 0.9], (10, 1)).astype(np.float32),
        global_orient=np.zeros((10, 3), dtype=np.float32),
        body_pose=np.zeros((10, 63), dtype=np.float32),
        foot_contact=np.ones((10, 2), dtype=np.float32),
        keypoints_3d=np.zeros((10, 24, 3), dtype=np.float32),
        metadata={"backend": "sam3dbody"},
    )
    m_path = save_human_motion(motion, tmp_path / "clip" / "motion.npz")
    # Drop root_pos z=0.20 so frame 0 immediately triggers a fall (< 0.45 m)
    traj = _standing_traj(t_len=10, fps=50.0)
    traj.root_pos[:, 2] = 0.20
    traj.metadata["physical_feasibility"] = {"status": "passed", "violations": [], "unchecked": []}

    monkeypatch.setattr(runner, "retarget_human_motion", lambda **kw: traj)
    monkeypatch.setattr(runner, "optimize_trajectory", lambda **kw: traj)

    cfg = load_control_config(
        "config/robots/roban_s17/control_roban_s17.yaml",
        "config/robots/roban_s17/robot_roban_s17.yaml",
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    _write_meta(ckpt_dir, cfg)
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: _RecordingOrtSession(0.0))

    rep = runner.run_pipeline(
        motion_path=m_path,
        runs_dir=tmp_path / "runs",
        experiment="rl_fall_gate",
        render_video=False,
        rl_policy=ckpt_dir / "policy.onnx",
    )
    run_dir = Path(rep["run_dir"])
    assert rep["physical_execution"]["status"] == "failed_fall"
    assert rep["physical_execution"]["fell"] is True
    assert "acc_limit_violation_rate" in rep["physical_execution"]
    assert rep["outputs"]["final_motion_npz"] is None
    assert rep["outputs"]["final_motion_pkl"] is None
    assert not (run_dir / "simulation" / "physical_motion.npz").exists()
    raw_rel = rep["outputs"]["rl_rollout_raw_npz"]
    assert raw_rel is not None and (run_dir / raw_rel).is_file()
    raw_loaded = load_robot_trajectory(run_dir / raw_rel)
    assert raw_loaded.metadata["physical_execution"]["status"] == "failed_fall"


def test_rl_quality_gate_catches_root_drift_yaw_and_forearm_fidelity_despite_zero_dof_error():
    from video_to_movement.pipeline.runner import _build_rl_execution_summary

    robot_yaml = "config/robots/roban_s17/robot_roban_s17.yaml"
    ctrl_yaml = "config/robots/roban_s17/control_roban_s17.yaml"
    robot_cfg = load_robot_config(robot_yaml)
    ctrl_cfg = load_control_config(ctrl_yaml, robot_yaml)
    limits = load_robot_limits(robot_yaml)

    traj = _standing_traj(t_len=20, fps=50.0)
    # Perfect local joints (dof_rmse == 0), but robot drifted 2.0 m in XY and rotated 90 deg in yaw!
    drifted_pos = traj.root_pos.copy()
    drifted_pos[:, 0] += 2.0
    yaw90 = np.tile(Rotation.from_euler("z", np.pi / 2).as_quat(), (20, 1))
    sim_stub = SimpleNamespace(
        sim_root_pos=drifted_pos,
        sim_root_rot_xyzw=yaw90,
        sim_dof_pos=traj.dof_pos.copy(),
        sim_dof_vel=np.zeros_like(traj.dof_pos),
        sim_com_pos=drifted_pos,
        foot_pos_l=np.zeros((20, 3)),
        foot_pos_r=np.zeros((20, 3)),
        sim_foot_contact=np.ones((20, 2), dtype=np.float32),
        worst_self_collision_mm=8.0,
        torque_saturation_rate=0.0,
        survived_steps=20,
        total_steps=20,
        fell_at_step=None,
        fps=50.0,
    )
    ctrl_stub = SimpleNamespace(meta=SimpleNamespace(actor_obs="proprio", history_length=4))
    fake_fid = {
        "torso_up_error_deg": {"mean": 20.0},
        "left": {"forearm_direction_error_deg": {"mean": 71.4}},
        "right": {"forearm_direction_error_deg": {"mean": 68.0}},
    }

    _, pe = _build_rl_execution_summary(
        optimized_traj=traj,
        rl_sim=sim_stub,
        rl_ctrl=ctrl_stub,
        rl_actions=[],
        ctrl_cfg=ctrl_cfg,
        robot_cfg=robot_cfg,
        limits=limits,
        policy_dt=0.02,
        resolved_rl_policy=Path("policy.onnx"),
        human_rl_fid=fake_fid,
    )
    assert pe["dof_tracking_rmse_rad"] == pytest.approx(0.0)
    assert pe["root_pos_err_m"] == pytest.approx(2.0)
    assert pe["final_root_xy_err_m"] == pytest.approx(2.0)
    assert pe["root_ori_err_deg"] == pytest.approx(90.0, abs=1e-3)
    assert pe["status"] == "degraded"
    assert {
        "worst_self_collision_mm",
        "root_pos_err_m",
        "root_ori_err_deg",
        "forearm_direction_error_deg",
        "torso_up_error_deg",
    }.issubset(set(pe["quality_violations"]))


