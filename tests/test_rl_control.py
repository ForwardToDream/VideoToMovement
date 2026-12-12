"""Unit & integration tests for universal ONNX RL motion tracking and pipeline integration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from video_to_movement.common import RobotTrajectoryData
from video_to_movement.control import (
    RLMotionTrackingController,
    RLPolicyMeta,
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
    assert policy_ticks == 15
    assert pd_ticks == 150
    assert len(recorder.calls) == 15
    assert (tmp_path / "sim_physics_rl_preview.jpg").is_file()


def test_rl_policy_meta_rejects_unknown_format(tmp_path):
    bad = tmp_path / "policy_meta.json"
    bad.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported RL policy format"):
        RLPolicyMeta.from_json(bad)


def test_pipeline_rl_policy_missing_file_raises(tmp_path, monkeypatch):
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

    with pytest.raises(FileNotFoundError, match="RL policy checkpoint not found"):
        runner.run_pipeline(
            motion_path=m_path,
            runs_dir=tmp_path / "runs",
            experiment="rl_missing",
            rl_policy=tmp_path / "missing.onnx",
        )

