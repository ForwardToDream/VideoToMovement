"""Unit tests for retargeting stage (Mink IK on Roban S17 & serialization)."""

from __future__ import annotations

import json
from pathlib import Path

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


def _make_synthetic_smpl24_motion(t_len: int = 12) -> HumanMotionData:
    """Create a 12-frame standing + right-arm-raise SMPL-24 motion in Z-up."""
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

    # Raise right arm forward & upward smoothly across frames
    for t in range(t_len):
        alpha = t / max(t_len - 1, 1)
        k3[t, 19] = [0.22 * alpha, -0.20, 1.12 + 0.28 * alpha]
        k3[t, 21] = [0.42 * alpha, -0.20, 0.88 + 0.62 * alpha]
        k3[t, 23] = [0.48 * alpha, -0.20, 0.78 + 0.78 * alpha]

    return HumanMotionData(
        fps=30.0,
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

    raw["joint_orders"]["xml_order"].reverse()
    robot_yaml.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="joint_orders.xml_order"):
        load_robot_config(robot_yaml)


def test_mink_retargeter_and_io_roundtrip(tmp_path):
    motion = _make_synthetic_smpl24_motion(t_len=12)
    spec = load_robot_spec("config/robots/roban_s17/robot_roban_s17.yaml")
    lo, hi = spec.pos_limits_rad

    traj = retarget_human_motion(motion, output_dir=tmp_path)
    assert traj.robot_name == "roban_s17"
    assert traj.dof_pos.shape == (12, 21)
    assert traj.root_pos.shape == (12, 3)
    assert traj.root_rot.shape == (12, 4)
    assert traj.com_pos is not None and np.all(np.isfinite(traj.com_pos))

    # Strict joint limits compliance
    assert np.all(traj.dof_pos >= np.array(lo) - 1e-4)
    assert np.all(traj.dof_pos <= np.array(hi) + 1e-4)

    # Right arm should move significantly more than stationary left arm
    r_arm_disp = np.linalg.norm(traj.dof_pos[-1, 17:21] - traj.dof_pos[0, 17:21])
    assert r_arm_disp > 0.3

    loaded = load_robot_trajectory(tmp_path / "retargeted.pkl")
    assert np.allclose(loaded.dof_pos, traj.dof_pos)

    csv_path = export_leju_gmr_csv(traj, tmp_path / "out.csv")
    rows = np.loadtxt(csv_path, delimiter=",")
    assert rows.shape == (12, 28)


def test_pipeline_reports_artifacts_returned_by_each_stage(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.touch()

    def extract_motion(*, output_dir, artifacts, **kwargs):
        motion = _make_synthetic_smpl24_motion()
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
    fidelity = report["motion_fidelity"]
    assert fidelity["status"] == "measured"
    for name in ("retargeted", "optimized"):
        arm = fidelity[name]["right"]["wrist_head_vector_error_arm_lengths"]
        assert arm["sample_count"] == fidelity["sample_count"]
        assert arm["p95"] >= 0 and 0 <= arm["worst_at_s"] <= 12 / 30
        assert fidelity[name]["left"]["foot_clearance_mm"]["sample_count"] == arm["sample_count"]
    assert report["physical_feasibility"]["status"] in {"passed", "failed"}
    assert json.loads((run_dir / "run.json").read_text())["status"] == "succeeded"


def test_mink_retargeter_arm_extension_through_singularity_is_continuous(tmp_path):
    """Sweeping elbow from straight arm to forward flexion should have no 180-deg roll jump."""
    t_len = 20
    motion = _make_synthetic_smpl24_motion(t_len=t_len)
    k3 = motion.keypoints_3d.copy()
    for t in range(t_len):
        alpha = t / (t_len - 1)
        # Keep shoulder->elbow nearly straight down on left arm, slowly flex wrist forward
        k3[t, 18] = [0.0, 0.20, 1.12]
        k3[t, 20] = [0.18 * alpha, 0.20, 0.88 + 0.14 * (alpha ** 2)]
        k3[t, 22] = [0.24 * alpha, 0.20, 0.80 + 0.18 * (alpha ** 2)]
    motion.keypoints_3d = k3

    traj = retarget_human_motion(motion, output_dir=tmp_path)
    cfg = load_retargeting_config("config/robots/roban_s17/retargeting_roban_s17.yaml")
    # Per-frame step stays within velocity limit AND arm extension shows no 180-deg roll jump
    max_step = float(np.max(np.abs(np.diff(traj.dof_pos, axis=0))))
    assert max_step <= cfg.max_joint_vel_rad_s / motion.fps + 0.05
    step_delta = np.max(np.abs(np.diff(traj.dof_pos[:, 13:17], axis=0)))
    assert step_delta < 0.35


def test_mink_retargeter_preserves_bilateral_foot_pitch_changes():
    motion = _make_synthetic_smpl24_motion(t_len=25)
    points = motion.keypoints_3d
    for ankle, toe, direction in ((7, 10, 1), (8, 11, -1)):
        pitch = direction * np.linspace(-0.30, 0.23, len(points))
        points[:, toe, 0] = points[:, ankle, 0] + 0.15 * np.cos(pitch)
        points[:, toe, 2] = points[:, ankle, 2] + 0.15 * np.sin(pitch)

    traj = retarget_human_motion(motion)
    robot_config = Path("config/robots/roban_s17/robot_roban_s17.yaml")
    scores = compute_motion_fidelity(motion, traj, traj, robot_config)["retargeted"]
    for side in ("left", "right"):
        assert scores[side]["foot_pitch_change_error_deg"]["mean"] < 3.0


@pytest.mark.parametrize(
    ("shoulder", "elbow", "wrist", "side", "sign"),
    ((16, 18, 20, "left", 1), (17, 19, 21, "right", -1)),
)
def test_mink_retargeter_starts_with_arm_already_elevated(shoulder, elbow, wrist, side, sign):
    motion = _make_synthetic_smpl24_motion(t_len=1)
    y = motion.keypoints_3d[0, shoulder, 1]
    motion.keypoints_3d[:, elbow] = [0.02, y + sign * 0.18, 1.58]
    motion.keypoints_3d[:, wrist] = [0.12, y + sign * 0.06, 1.78]

    traj = retarget_human_motion(motion)
    robot_config = Path("config/robots/roban_s17/robot_roban_s17.yaml")
    scores = compute_motion_fidelity(motion, traj, traj, robot_config)["retargeted"]
    assert scores[side]["forearm_direction_error_deg"]["mean"] < 10.0
    assert scores["torso_up_error_deg"]["mean"] < 5.0


def test_mink_retargeter_enforces_min_knee_and_self_collision_avoidance():
    """Verify minimum knee angle guard and active CollisionAvoidanceLimit against torso."""
    from video_to_movement.retargeting import MinkHumanRetargeter
    import mujoco as mj

    spec = load_robot_spec("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_retargeting_config("config/robots/roban_s17/retargeting_roban_s17.yaml")
    retargeter = MinkHumanRetargeter(spec, cfg)
    assert len(retargeter.limits) == 3

    # Force hyper-straight knees and drive left wrist straight into pelvis/torso
    t_len = 16
    motion = _make_synthetic_smpl24_motion(t_len=t_len)
    k3 = motion.keypoints_3d.copy()
    k3[:, 4] = [0.0, 0.11, 0.48]
    k3[:, 5] = [0.0, -0.11, 0.48]
    for t in range(t_len):
        alpha = t / (t_len - 1)
        k3[t, 18] = [0.04, 0.18 * (1.0 - 0.5 * alpha), 1.12]
        k3[t, 20] = [0.02, 0.18 * (1.0 - alpha), 0.96]
        k3[t, 22] = [0.02, 0.18 * (1.0 - alpha), 0.94]
    motion.keypoints_3d = k3

    traj = retargeter.retarget(motion)
    kl4 = traj.joint_names.index("leg_l4_joint")
    kr4 = traj.joint_names.index("leg_r4_joint")
    assert float(traj.dof_pos[:, kl4].min()) >= cfg.min_knee_angle_rad - 1e-3
    assert float(traj.dof_pos[:, kr4].min()) >= cfg.min_knee_angle_rad - 1e-3

    # Verify zero severe arm-vs-torso penetration (> 4 mm) in MuJoCo
    m = retargeter.model
    d = mj.MjData(m)
    floor_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
    q_wxyz = traj.root_rot[:, [3, 0, 1, 2]]
    worst_sc = 0.0
    for t in range(t_len):
        d.qpos[:3] = traj.root_pos[t]
        d.qpos[3:7] = q_wxyz[t]
        d.qpos[7 : 7 + traj.dof_pos.shape[1]] = traj.dof_pos[t]
        mj.mj_forward(m, d)
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 == floor_id or c.geom2 == floor_id:
                continue
            worst_sc = max(worst_sc, float(-c.dist))
    assert worst_sc < 0.004


def test_mink_retargeter_recovers_from_inverted_shoulder_roll_trap():
    """An arm trapped in an inverted shoulder-roll branch (r2=-3.3, r1=+2.09) must recover."""
    from video_to_movement.retargeting import MinkHumanRetargeter

    spec = load_robot_spec("config/robots/roban_s17/robot_roban_s17.yaml")
    cfg = load_retargeting_config("config/robots/roban_s17/retargeting_roban_s17.yaml")
    retargeter = MinkHumanRetargeter(spec, cfg, defer_arm_velocity_limits=True)

    motion = _make_synthetic_smpl24_motion(t_len=2)
    # Put right hand cleanly bent in front of chest
    pts = motion.keypoints_3d[0].copy()
    pts[19] = [0.05, -0.22, 1.15]  # R_ELB down-forward
    pts[21] = [0.24, -0.06, 1.25]  # R_WRI in front of chest
    targets = retargeter._build_frame_targets(pts, leg_scale=0.8, torso_scale=0.8, ground_z=0.0)

    # Deliberately trap right arm in the inverted gimbal branch seen on overhead dances
    q = retargeter.configuration.data.qpos.copy()
    for name, val in (
        ("zarm_r1_joint", 2.09),
        ("zarm_r2_joint", -3.30),
        ("zarm_r3_joint", 1.57),
        ("zarm_r4_joint", 0.05),
    ):
        jid = retargeter.model.joint(name).id
        q[retargeter.model.jnt_qposadr[jid]] = val
    retargeter.configuration.update(q)

    err_before = retargeter._arm_direction_error_rad(retargeter.configuration.data, "r", targets)
    assert err_before > np.deg2rad(45.0)
    assert retargeter._recover_arm_branches(targets) is True
    err_after = retargeter._arm_direction_error_rad(retargeter.configuration.data, "r", targets)
    r2_after = float(
        retargeter.configuration.data.qpos[
            retargeter.model.jnt_qposadr[retargeter.model.joint("zarm_r2_joint").id]
        ]
    )
    assert err_after < np.deg2rad(15.0)
    assert abs(r2_after) < 2.0
