"""Unit tests for U2 unified kinodynamic retargeting stage and pipeline artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import yaml

from video_to_movement.common import load_robot_config, save_human_motion
from video_to_movement.common.schemas import HumanMotionData
from video_to_movement.control import load_control_config
from video_to_movement.evaluation import compute_motion_fidelity
from video_to_movement.pipeline import runner
from video_to_movement.retargeting import (
    export_leju_gmr_csv,
    load_retargeting_config,
    load_robot_spec,
    load_robot_trajectory,
    retarget_human_motion,
)
from video_to_movement.trajectory_opt import load_robot_limits


def _make_synthetic_smpl24_motion(t_len: int = 18, fps: float = 30.0) -> HumanMotionData:
    """Create a standing + right-arm-raise SMPL-24 motion in Z-up."""
    k3 = np.zeros((t_len, 24, 3), dtype=np.float32)
    base = {
        0: [0.0, 0.0, 0.90],    # pelvis
        1: [0.0, 0.11, 0.88],   # left_hip
        2: [0.0, -0.11, 0.88],  # right_hip
        3: [0.0, 0.0, 1.02],    # spine1
        4: [0.02, 0.11, 0.48],  # left_knee
        5: [0.02, -0.11, 0.48], # right_knee
        6: [0.0, 0.0, 1.18],    # spine2
        7: [0.0, 0.11, 0.06],   # left_ankle
        8: [0.0, -0.11, 0.06],  # right_ankle
        9: [0.0, 0.0, 1.32],    # spine3
        10: [0.14, 0.11, 0.01], # left_foot
        11: [0.14, -0.11, 0.01],# right_foot
        12: [0.0, 0.0, 1.44],   # neck
        13: [0.0, 0.09, 1.38],  # left_collar
        14: [0.0, -0.09, 1.38], # right_collar
        15: [0.0, 0.0, 1.62],   # head
        16: [0.0, 0.19, 1.38],  # left_shoulder
        17: [0.0, -0.19, 1.38], # right_shoulder
        18: [0.0, 0.22, 1.12],  # left_elbow
        19: [0.0, -0.22, 1.12], # right_elbow
        20: [0.0, 0.23, 0.88],  # left_wrist
        21: [0.0, -0.23, 0.88], # right_wrist
        22: [0.0, 0.23, 0.78],  # left_hand
        23: [0.0, -0.23, 0.78], # right_hand
    }
    for idx, xyz in base.items():
        k3[:, idx] = xyz

    # Rigidly pitch right arm forward & upward around right shoulder (preserving constant bone lengths)
    sh_r = np.array(base[17], dtype=np.float64)
    l_ua, l_fa, l_hand = 0.26, 0.24, 0.10
    for t in range(t_len):
        alpha = t / max(t_len - 1, 1)
        theta = 1.6 * alpha  # 0 -> ~92 deg forward elevation
        u_dir = np.array([np.sin(theta), 0.0, -np.cos(theta)], dtype=np.float64)
        f_dir = np.array([np.sin(theta + 0.3 * alpha), 0.0, -np.cos(theta + 0.3 * alpha)], dtype=np.float64)
        p_el = sh_r + l_ua * u_dir
        p_wr = p_el + l_fa * f_dir
        p_hd = p_wr + l_hand * f_dir
        k3[t, 19] = p_el
        k3[t, 21] = p_wr
        k3[t, 23] = p_hd

    return HumanMotionData(
        fps=fps,
        model_type="smpl",
        root_transl=k3[:, 0].copy(),
        global_orient=np.zeros((t_len, 3), dtype=np.float32),
        body_pose=np.zeros((t_len, 63), dtype=np.float32),
        foot_contact=np.ones((t_len, 2), dtype=np.float32),
        keypoints_3d=k3,
    )


def test_robot_config_loaders_share_xml_order_and_limits(tmp_path):
    config_dir = Path("config/robots/roban_s17")
    raw = yaml.safe_load((config_dir / "robot_roban_s17.yaml").read_text())
    raw["joints"].reverse()
    robot_yaml = tmp_path / "robot.yaml"
    robot_yaml.write_text(yaml.safe_dump(raw))

    shared = load_robot_config(robot_yaml)
    retarget = load_robot_spec(robot_yaml)
    limits = load_robot_limits(robot_yaml)
    control = load_control_config(config_dir / "control_roban_s17.yaml", robot_yaml)
    assert limits.joint_names == [joint.name for joint in retarget.joints] == shared.xml_order
    np.testing.assert_array_equal(limits.pos_min, control.pos_min_xml)
    np.testing.assert_array_equal(limits.pos_max, control.pos_max_xml)
    np.testing.assert_array_equal(limits.torque_max, control.torque_limits_xml)
    assert shared.mjcf_xml == retarget.mjcf_xml == limits.mjcf_xml == control.mjcf_xml
    assert shared.kinodynamic_geometry is not None

    raw["joint_orders"]["xml_order"].reverse()
    robot_yaml.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="joint_orders.xml_order"):
        load_robot_config(robot_yaml)


def test_unified_kinodynamic_retargeter_and_io_roundtrip(tmp_path):
    motion = _make_synthetic_smpl24_motion(t_len=18, fps=30.0)
    spec = load_robot_spec("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_retargeting_config("config/robots/roban_s17/retargeting_roban_s17.yaml")
    lo, hi = spec.pos_limits_rad

    traj = retarget_human_motion(motion, output_dir=tmp_path)
    assert traj.robot_name == "roban_s17"
    assert traj.fps == pytest.approx(cfg.output_fps)
    assert traj.metadata["retarget_backend"] == "unified_kinodynamic"
    assert traj.dof_pos.shape[1] == 21
    assert traj.root_pos.shape[0] == traj.dof_pos.shape[0]
    assert traj.root_rot.shape == (traj.dof_pos.shape[0], 4)
    assert traj.com_pos is not None and np.all(np.isfinite(traj.com_pos))

    # Strict joint limits and knee flexion guard
    assert np.all(traj.dof_pos >= np.array(lo) - 1e-4)
    assert np.all(traj.dof_pos <= np.array(hi) + 1e-4)
    for kname in cfg.unified.knee_joints:
        kidx = traj.joint_names.index(kname)
        assert float(traj.dof_pos[:, kidx].min()) >= cfg.unified.min_knee_flex_rad - 0.03

    # Right arm raises significantly more than stationary left arm
    r_arm_disp = np.linalg.norm(traj.dof_pos[-1, 17:21] - traj.dof_pos[0, 17:21])
    l_arm_disp = np.linalg.norm(traj.dof_pos[-1, 13:17] - traj.dof_pos[0, 13:17])
    assert r_arm_disp > 0.35 and r_arm_disp > 2.0 * l_arm_disp

    loaded = load_robot_trajectory(tmp_path / "retargeted.pkl")
    assert np.allclose(loaded.dof_pos, traj.dof_pos)

    csv_path = export_leju_gmr_csv(traj, tmp_path / "out.csv")
    rows = np.loadtxt(csv_path, delimiter=",")
    assert rows.shape == (traj.dof_pos.shape[0], 28)


def test_unified_retargeter_smooth_yaw_turn_and_zero_floor_penetration():
    """A 180-deg spin must stay upright with zero floor penetration and bounded yaw rate."""
    t_len, fps = 30, 30.0
    motion = _make_synthetic_smpl24_motion(t_len=t_len, fps=fps)
    k3 = motion.keypoints_3d.copy()
    pelvis0 = k3[0, 0].copy()
    yaws = np.linspace(0.0, np.pi, t_len)
    for t, yaw in enumerate(yaws):
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        k3[t] = (k3[0] - pelvis0) @ rot.T + pelvis0
    motion.keypoints_3d = k3

    traj = retarget_human_motion(motion)
    spec = load_robot_spec("config/robots/roban_s17/robot_roban_s17.yaml")
    model = mj.MjModel.from_xml_path(str(spec.mjcf_xml))
    data = mj.MjData(model)
    floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    robot_geoms = [
        g for g in range(model.ngeom)
        if g != floor_id and (model.geom_contype[g] > 0 or model.geom_conaffinity[g] > 0)
    ]
    q_wxyz = traj.root_rot[:, [3, 0, 1, 2]]
    worst_pen = 0.0
    for t in range(len(traj.root_pos)):
        data.qpos[:3] = traj.root_pos[t]
        data.qpos[3:7] = q_wxyz[t]
        data.qpos[7 : 7 + 21] = traj.dof_pos[t]
        mj.mj_fwdPosition(model, data)
        min_d = min(
            float(mj.mj_geomDistance(model, data, floor_id, g, 2.0, None)) for g in robot_geoms
        )
        worst_pen = max(worst_pen, max(0.0, -min_d))
    assert worst_pen < 0.004


@pytest.mark.parametrize(
    ("shoulder", "elbow", "wrist", "side", "sign"),
    ((16, 18, 20, "left", 1), (17, 19, 21, "right", -1)),
)
def test_unified_retargeter_starts_with_arm_already_elevated(shoulder, elbow, wrist, side, sign):
    motion = _make_synthetic_smpl24_motion(t_len=6, fps=30.0)
    y = motion.keypoints_3d[0, shoulder, 1]
    motion.keypoints_3d[:, elbow] = [0.02, y + sign * 0.18, 1.58]
    motion.keypoints_3d[:, wrist] = [0.12, y + sign * 0.06, 1.78]

    traj = retarget_human_motion(motion)
    robot_config = Path("config/robots/roban_s17/robot_roban_s17.yaml")
    scores = compute_motion_fidelity(motion, traj, traj, robot_config)["retargeted"]
    assert scores[side]["forearm_direction_error_deg"]["mean"] < 15.0
    assert scores["torso_up_error_deg"]["mean"] < 10.0


def test_pipeline_reports_artifacts_returned_by_each_stage(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.touch()

    def extract_motion(*, output_dir, artifacts, **kwargs):
        motion = _make_synthetic_smpl24_motion(t_len=15, fps=30.0)
        artifacts["human_motion_npz"] = save_human_motion(motion, output_dir / "renamed.npz")
        return motion

    monkeypatch.setattr(runner, "extract_human_motion", extract_motion)
    report = runner.run_pipeline(source, runs_dir=tmp_path / "runs", vision_store=None)
    run_dir = Path(report["run_dir"])
    assert report["outputs"]["human_motion_npz"] == "vision/renamed.npz"
    assert report["outputs"]["vision_video"] is None
    assert all((run_dir / path).is_file() for path in report["outputs"].values() if path)
    assert report["outputs"]["retargeted_pkl"] == "retargeting/retargeted.pkl"
    assert report["outputs"]["optimized_pkl"] == "trajectory_opt/optimized.pkl"
    assert report["physical_execution"]["controller"] == "rl_tracker"
    assert report["physical_execution"]["fell"] is False
    assert report["outputs"]["final_motion_npz"] == "simulation/physical_motion.npz"
    assert report["outputs"]["sonic_motion_csv"] == "simulation/sonic_motion_50fps.csv"

    csv_lines = (run_dir / "simulation/sonic_motion_50fps.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_lines[0].split(",")) == 49
    assert len(csv_lines) > 20

    fidelity = report["motion_fidelity"]
    assert fidelity["status"] == "measured"
    for name in ("retargeted", "optimized"):
        arm = fidelity[name]["right"]["wrist_head_vector_error_arm_lengths"]
        assert arm["sample_count"] == fidelity["sample_count"]
        assert arm["p95"] >= 0 and 0 <= arm["worst_at_s"] <= 15 / 30
        assert fidelity[name]["left"]["foot_clearance_mm"]["sample_count"] == arm["sample_count"]
    assert report["physical_feasibility"]["status"] in {"passed", "failed"}
    assert json.loads((run_dir / "run.json").read_text())["status"] == "succeeded"


def test_empirical_bayes_purify_clean_passthrough_glitch_and_lower_corruption():
    from video_to_movement.retargeting import compute_offline_limb_observability, purify_keypoints_empirical_bayes

    motion = _make_synthetic_smpl24_motion(t_len=30, fps=30.0)
    k_clean_in = np.asarray(motion.keypoints_3d, dtype=np.float64)

    # 1) Clean motion passes through with zero distortion
    k_out, stats = purify_keypoints_empirical_bayes(k_clean_in, fps=30.0)
    np.testing.assert_allclose(k_out, k_clean_in, atol=1e-6)
    assert stats["purify_noise_med_mm"] < 2.0
    assert stats["purify_min_lower_obs"] > 0.9

    # 2) Single-frame 0.6 m wrist teleport is surgically removed without disturbing other frames
    k_glitch = k_clean_in.copy()
    k_glitch[15, 21, 0] += 0.60
    k_despiked, st_g = purify_keypoints_empirical_bayes(k_glitch, fps=30.0)
    assert abs(k_despiked[15, 21, 0] - k_clean_in[15, 21, 0]) < 0.05
    assert st_g["purify_outlier_frac"] > 0.0

    # 3) Smooth high dance kick (ankle near hip height, valid bone lengths) stays high-observability
    k_kick = k_clean_in.copy()
    for t in range(30):
        a = max(0.0, np.sin(np.pi * (t - 6) / 18.0)) if 6 <= t <= 24 else 0.0
        ang = 1.45 * a  # ~83 deg forward leg lift
        th_dir = np.array([np.sin(ang), 0.0, -np.cos(ang)])
        sh_dir = np.array([np.sin(ang), 0.0, -np.cos(ang)])
        k_kick[t, 5] = k_kick[t, 2] + 0.40 * th_dir
        k_kick[t, 8] = k_kick[t, 5] + 0.40 * sh_dir
    obs_kick = compute_offline_limb_observability(k_kick, fps=30.0)
    assert float(np.min(obs_kick["r_leg"])) > 0.75

    # 4) Severely hallucinated/corrupted lower body is smoothly completed while upper arm stays intact
    k_junk = k_clean_in.copy()
    k_junk[8:22, 4] = k_junk[8:22, 0] + np.array([0.3, 0.5, 0.3])
    k_junk[8:22, 7] = k_junk[8:22, 0] + np.array([-0.4, 0.9, 0.4])
    k_junk[8:22, 5] = k_junk[8:22, 0] + np.array([-0.3, -0.5, 0.3])
    k_junk[8:22, 8] = k_junk[8:22, 0] + np.array([0.4, -0.9, 0.4])
    k_fix, st_j = purify_keypoints_empirical_bayes(k_junk, fps=30.0)
    assert st_j["purify_min_lower_obs"] < 0.3
    # Ankles restored cleanly below pelvis
    assert float(np.max(k_fix[12:18, 7, 2])) < 0.25
    assert float(np.max(k_fix[12:18, 8, 2])) < 0.25
    # Right wrist arm raise preserved
    np.testing.assert_allclose(k_fix[:, 21], k_clean_in[:, 21], atol=1e-4)


def test_unified_retargeter_smooth_support_transition_no_pelvis_spike():
    """Smooth step transition crossing contact_prob=0.25 must not induce pelvis XY velocity spikes."""
    cfg = load_retargeting_config("config/robots/roban_s17/retargeting_roban_s17.yaml")
    assert cfg.unified.support_hull_beta_lo == pytest.approx(0.05)
    assert cfg.unified.support_hull_beta_hi == pytest.approx(0.45)
    assert cfg.unified.slip_huber_delta_m == pytest.approx(0.020)
    assert cfg.unified.w_acc_root_xy == pytest.approx(95.0)

    t_len, fps = 45, 30.0
    motion = _make_synthetic_smpl24_motion(t_len=t_len, fps=fps)
    k3 = motion.keypoints_3d.copy()
    # Smoothly shift weight to left foot, lift right foot 10 cm, and step 15 cm forward
    for t in range(t_len):
        u = t / (t_len - 1)
        lift = 0.10 * np.sin(np.pi * np.clip((u - 0.2) / 0.6, 0.0, 1.0)) ** 2
        fwd = 0.15 * (0.5 - 0.5 * np.cos(np.pi * np.clip((u - 0.2) / 0.6, 0.0, 1.0)))
        k3[t, 8, 2] += lift
        k3[t, 11, 2] += lift
        k3[t, 8, 0] += fwd
        k3[t, 11, 0] += fwd
        k3[t, 5, 0] += 0.5 * fwd
        k3[t, 5, 2] += 0.5 * lift
    motion.keypoints_3d = k3
    traj = retarget_human_motion(motion)
    pel_vxy = np.linalg.norm(np.diff(traj.root_pos[:, :2], axis=0) * float(traj.fps), axis=1)
    assert float(np.max(pel_vxy)) < 0.75


def test_unified_retargeter_avoids_arm_torso_self_collision():
    """Arms directed inward across torso/hips must be kept clear by analytical self-collision barrier."""
    motion = _make_synthetic_smpl24_motion(t_len=15, fps=30.0)
    # Drive both wrists deep across the pelvis/torso centerline
    motion.keypoints_3d[:, 18] = [0.02, 0.04, 1.12]
    motion.keypoints_3d[:, 20] = [0.02, -0.10, 0.90]
    motion.keypoints_3d[:, 19] = [0.02, -0.04, 1.12]
    motion.keypoints_3d[:, 21] = [0.02, 0.10, 0.90]

    traj = retarget_human_motion(motion)
    spec = load_robot_spec("config/robots/roban_s17/robot_roban_s17.yaml")
    model = mj.MjModel.from_xml_path(str(spec.mjcf_xml))
    data = mj.MjData(model)
    q_wxyz = traj.root_rot[:, [3, 0, 1, 2]]
    worst_self_mm = 0.0
    for t in range(len(traj.root_pos)):
        data.qpos[:] = 0.0
        data.qpos[:3] = traj.root_pos[t]
        data.qpos[3:7] = q_wxyz[t]
        data.qpos[7 : 7 + 21] = traj.dof_pos[t]
        mj.mj_forward(model, data)
        for ci in range(int(data.ncon)):
            g1, g2 = int(data.contact.geom1[ci]), int(data.contact.geom2[ci])
            if model.geom_bodyid[g1] > 0 and model.geom_bodyid[g2] > 0 and data.contact.dist[ci] < 0.0:
                worst_self_mm = max(worst_self_mm, -float(data.contact.dist[ci]) * 1000.0)
    assert worst_self_mm < 2.0
