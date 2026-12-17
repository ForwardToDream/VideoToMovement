"""Unit tests for the real-time causal ``streaming_movement`` package."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from streaming_movement import (
    AdaptiveJointCriticallyDampedFilter,
    AnisotropicCoherenceOneEuro,
    CausalKinodynamicRetargeter,
    CausalObservabilityTracker,
    CausalRetargetConfig,
    LiveBufferConfig,
    LiveSonicReferenceBuffer,
    SimulatedCameraConfig,
    SimulatedSkeletonCameraStream,
    SimulatedVideoCameraStream,
    SonicRefFrame,
    StreamingPipelineConfig,
    ZeroLagAnisoHuberGate,
    assemble_smpl24_conf,
    build_streaming_filters,
    frustum_observability,
    run_streaming_pipeline,
)
from video_to_movement.common import (
    HumanMotionData,
    load_human_motion,
    load_robot_trajectory,
    load_trajectory_pkl,
    save_human_motion,
)
from video_to_movement.control import load_control_config, load_sonic_csv

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CFG = ROOT / "config/robots/roban_s17/robot_roban_s17.yaml"
RETARGET_CFG = ROOT / "config/robots/roban_s17/retargeting_roban_s17.yaml"
CONTROL_CFG = ROOT / "config/robots/roban_s17/control_roban_s17.yaml"


def _make_standing_smpl24(*, left_arm_raise: float = 0.0, right_arm_raise: float = 0.0) -> np.ndarray:
    """Build an anatomically plausible Z-up SMPL-24 skeleton facing +X."""
    k = np.zeros((24, 3), dtype=np.float64)
    k[0] = [0.0, 0.0, 0.92]     # pelvis
    k[1] = [0.0, 0.10, 0.90]    # L hip
    k[2] = [0.0, -0.10, 0.90]   # R hip
    k[3] = [0.0, 0.0, 1.07]     # spine1
    k[4] = [0.02, 0.10, 0.48]   # L knee
    k[5] = [0.02, -0.10, 0.48]  # R knee
    k[6] = [0.0, 0.0, 1.22]     # spine2
    k[7] = [0.0, 0.10, 0.07]    # L ankle
    k[8] = [0.0, -0.10, 0.07]   # R ankle
    k[9] = [0.0, 0.0, 1.36]     # spine3
    k[10] = [0.14, 0.10, 0.02]  # L toe
    k[11] = [0.14, -0.10, 0.02] # R toe
    k[12] = [0.0, 0.0, 1.44]    # neck
    k[13] = [0.0, 0.10, 1.41]   # L collar
    k[14] = [0.0, -0.10, 1.41]  # R collar
    k[15] = [0.0, 0.0, 1.62]    # head
    k[16] = [0.0, 0.18, 1.42]   # L shoulder
    k[17] = [0.0, -0.18, 1.42]  # R shoulder

    # Arms default hanging down (-Z), optionally raised laterally/forward
    for side, s_idx, e_idx, w_idx, h_idx, raise_val in (
        (1.0, 16, 18, 20, 22, left_arm_raise),
        (-1.0, 17, 19, 21, 23, right_arm_raise),
    ):
        el_dir = np.array([0.25 * raise_val, side * (0.12 + 0.85 * raise_val), -(1.0 - 0.85 * raise_val)])
        el_dir /= np.linalg.norm(el_dir)
        wr_dir = np.array([0.35 * raise_val, side * (0.10 + 0.75 * raise_val), -(1.0 - 1.15 * raise_val)])
        wr_dir /= np.linalg.norm(wr_dir)
        k[e_idx] = k[s_idx] + 0.28 * el_dir
        k[w_idx] = k[e_idx] + 0.25 * wr_dir
        k[h_idx] = k[w_idx] + 0.05 * wr_dir
    return k


def test_keypoint_filters_reject_glitches_and_damp_depth_anisotropically():
    dt = 1.0 / 30.0
    base = _make_standing_smpl24()

    for flt in (AnisotropicCoherenceOneEuro(), ZeroLagAnisoHuberGate()):
        flt.reset()
        for _ in range(5):
            flt.filter(base, dt)
        # Single-frame 0.65 m teleport spike on left wrist (index 20)
        glitched = base.copy()
        glitched[20] += np.array([0.65, 0.0, 0.0])
        out = flt.filter(glitched, dt)
        disp = float(np.linalg.norm(out[20] - base[20]))
        assert disp < 0.15, f"Expected Huber clamp to reject 0.65 m glitch, got {disp:.3f} m"

    # Anisotropic depth damping: identical alternating jitter on X_w vs Y_w -> X_w attenuated more
    for flt in (AnisotropicCoherenceOneEuro(), ZeroLagAnisoHuberGate()):
        flt.reset()
        flt.filter(base, dt)
        xs, ys = [], []
        for i in range(60):
            jitter = 0.04 * (1.0 if i % 2 == 0 else -1.0)
            k = base.copy()
            k[20, 0] += jitter
            k[20, 1] += jitter
            out = flt.filter(k, dt)
            if i >= 15:
                xs.append(out[20, 0] - base[20, 0])
                ys.append(out[20, 1] - base[20, 1])
        assert float(np.std(xs)) < float(np.std(ys)) * 0.65


def test_adaptive_joint_critically_damped_filter_attenuates_tremor_and_respects_limits():
    n_dof = 6
    groups = ["left_leg", "left_leg", "right_leg", "right_leg", "left_arm", "right_arm"]
    pos_lo = np.full(n_dof, -1.5)
    pos_hi = np.full(n_dof, 1.5)
    vel_max = np.full(n_dof, 8.0)
    acc_max = np.full(n_dof, 60.0)

    flt = AdaptiveJointCriticallyDampedFilter(groups, pos_lo, pos_hi, vel_max, acc_max)
    dt = 1.0 / 30.0
    raw_seq, filt_seq = [], []
    p0 = np.array([0.0, 0.0, 0.75])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    for i in range(90):
        t = i * dt
        # Slow 0.8 Hz clean wave + 12 Hz harsh jitter + occasional out-of-limit spike
        j_in = 0.4 * math.sin(2.0 * math.pi * 0.8 * t) + 0.12 * math.sin(2.0 * math.pi * 12.0 * t)
        j_vec = np.full(n_dof, j_in)
        if i == 40:
            j_vec[:] = 3.0  # out of bounds spike
        fp, fq, fj, fvj = flt.step(p0, q0, j_vec, dt)
        assert np.all(fj >= pos_lo - 1e-9) and np.all(fj <= pos_hi + 1e-9)
        assert np.all(np.abs(fvj) <= vel_max + 1e-9)
        assert abs(float(np.linalg.norm(fq)) - 1.0) < 1e-6
        raw_seq.append(j_vec.copy())
        filt_seq.append(fj.copy())

    raw_acc = np.diff(np.asarray(raw_seq), n=2, axis=0)
    filt_acc = np.diff(np.asarray(filt_seq), n=2, axis=0)
    assert float(np.std(filt_acc)) < float(np.std(raw_acc)) * 0.35


def test_causal_observability_tracker_clean_high_kick_and_hallucination():
    assert frustum_observability(0.5, 0.5) > 0.99
    assert frustum_observability(-0.05, 0.5) < 0.1
    assert frustum_observability(0.5, 1.05) < 0.1

    tracker = CausalObservabilityTracker()
    base = _make_standing_smpl24()
    dt = 1.0 / 30.0

    # 1) Clean upright standing -> high observability
    for _ in range(5):
        obs = tracker.update(base, None, dt)
    assert obs["l_leg"] > 0.95 and obs["r_leg"] > 0.95
    assert obs["l_uarm"] > 0.95 and obs["r_uarm"] > 0.95

    # 2) Smooth high kick (left ankle smoothly rises to hip height) -> stays observable!
    for i in range(18):
        alpha = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / 18.0))
        kick = base.copy()
        kick[4] = kick[1] + np.array([0.42 * alpha, 0.0, -0.42 * (1.0 - alpha)])
        kick[7] = kick[4] + np.array([0.41 * alpha, 0.0, -0.41 * (1.0 - alpha)])
        kick[10] = kick[7] + np.array([0.12, 0.0, 0.0])
        obs_k = tracker.update(kick, None, dt)
    assert obs_k["l_leg"] > 0.70, f"Smooth high kick wrongly penalized: l_leg={obs_k['l_leg']:.3f}"

    # 3) Wild lower-body hallucination with kpts_conf=None -> legs drop sharply, arms stay high
    tracker.reset()
    for i in range(12):
        junk = base.copy()
        junk[4] = junk[0] + np.array([0.35, 0.65, 0.30])
        junk[7] = junk[0] + np.array([-0.45, 1.05, 0.45])
        junk[5] = junk[0] + np.array([-0.35, -0.75, 0.25])
        junk[8] = junk[0] + np.array([0.50, -1.10, 0.40])
        obs_j = tracker.update(junk, None, dt)
    assert obs_j["l_leg"] < 0.15 and obs_j["r_leg"] < 0.15
    assert obs_j["l_uarm"] > 0.90 and obs_j["r_uarm"] > 0.90


def test_live_sonic_reference_buffer_resampling_and_timeout_states():
    buf = LiveSonicReferenceBuffer(
        LiveBufferConfig(policy_dt=0.02, cursor_delay_s=0.06, fresh_timeout_s=0.15, hold_timeout_s=0.50)
    )
    n_dof = 4
    # Reject NaN / invalid quaternion
    bad = SonicRefFrame(np.zeros(3), np.array([0.0, 0.0, 0.0, 0.0]), np.zeros(n_dof), np.zeros(n_dof))
    assert not buf.push(0.0, bad)
    assert buf.rejected_frames == 1

    # Push 10 frames over 0.18s with linear root motion & smooth yaw
    for i in range(10):
        t = i * 0.02
        yaw = 0.5 * t
        f = SonicRefFrame(
            pos=np.array([t, 0.0, 0.8]),
            quat=np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]),
            jpos=np.full(n_dof, t),
            jvel=np.ones(n_dof),
        )
        assert buf.push(t, f, epoch=1, seq=i + 1)

    assert buf.ready(0.18)
    win, status = buf.sample_window(0.18, (0, 1, 2))
    assert status == "live" and len(win) == 3
    # Cursor is at 0.18 - 0.06 = 0.12 s
    assert abs(win[0].pos[0] - 0.12) < 1e-6
    assert abs(win[1].pos[0] - 0.14) < 1e-6
    assert abs(win[2].pos[0] - 0.16) < 1e-6

    # Hold between fresh_timeout (0.15s) and hold_timeout (0.50s)
    win_h, status_h = buf.sample_window(0.45, (0, 1, 2))
    assert status_h == "hold"
    assert np.allclose(win_h[0].jvel, 0.0)

    # Degraded past hold_timeout
    win_d, status_d = buf.sample_window(0.80, (0, 1, 2))
    assert status_d == "degraded"
    assert np.allclose(win_d[0].jvel, 0.0)

    # Calibration epoch change flushes buffer
    f_new = SonicRefFrame(np.array([0.0, 0.0, 0.8]), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(n_dof), np.zeros(n_dof))
    assert buf.push(1.0, f_new, epoch=2, seq=1)
    assert not buf.ready(1.0)


@pytest.mark.parametrize("preset", ["raw", "fast", "balanced", "smooth"])
def test_causal_retargeter_all_presets_valid_and_within_limits(preset):
    ctrl_cfg = load_control_config(CONTROL_CFG, ROBOT_CFG)
    ret = CausalKinodynamicRetargeter(
        ROBOT_CFG, RETARGET_CFG, ctrl_cfg, cfg=CausalRetargetConfig(filter_preset=preset)
    )
    dt = 1.0 / 30.0
    for i in range(12):
        k = _make_standing_smpl24(left_arm_raise=0.5 * math.sin(i * 0.25))
        out = ret.step(k, i * dt, valid=True)
        assert out.valid and out.state == "TRACKING"
        assert np.all(np.isfinite(out.qpos_xml))
        assert np.all(np.isfinite(out.sonic_frame.jpos))
        assert np.all(np.isfinite(out.sonic_frame.jvel))
        j = out.qpos_xml[7:]
        assert np.all(j >= ret.pos_lo - 1e-5) and np.all(j <= ret.pos_hi + 1e-5)


def test_causal_retargeter_partial_body_mirror_and_hold_safe_stand():
    ctrl_cfg = load_control_config(CONTROL_CFG, ROBOT_CFG)

    # 1) Upper-body-only (lower confidence = 0, hallucinated lower body): legs remain calm & near neutral
    ret = CausalKinodynamicRetargeter(ROBOT_CFG, RETARGET_CFG, ctrl_cfg, cfg=CausalRetargetConfig(filter_preset="balanced"))
    conf_upper_only = assemble_smpl24_conf(
        l_hip=0.1, r_hip=0.1, l_knee=0.0, r_knee=0.0, l_ankle=0.0, r_ankle=0.0, l_toe=0.0, r_toe=0.0,
        l_sh=0.95, r_sh=0.95, l_el=0.95, r_el=0.95, l_wr=0.95, r_wr=0.95, head=0.95,
    )
    dt = 1.0 / 30.0
    leg_idx = [i for i, g in enumerate(ret.joint_groups) if "leg" in g]
    for i in range(20):
        k = _make_standing_smpl24(left_arm_raise=0.7 * math.sin(i * 0.2))
        # Wild hallucinated lower body that should be ignored via observability MAP
        k[4] = k[0] + np.array([0.4, 0.7, 0.3])
        k[7] = k[0] + np.array([-0.5, 1.0, 0.4])
        out = ret.step(k, i * dt, valid=True, kpts_conf=conf_upper_only)
    assert out.upper_obs > 0.70 and out.lower_obs < 0.25
    assert float(np.max(np.abs(out.qpos_xml[7:][leg_idx] - ret.q_stand_xml[leg_idx]))) < 0.65

    # 2) Missing frames transition TRACKING -> HOLD -> SAFE_STAND
    out_hold = ret.step(None, 20 * dt + 0.05, valid=False)
    assert out_hold.state == "HOLD" and out_hold.valid
    t_cur = 20 * dt + 0.05
    for _ in range(12):
        t_cur += 0.05
        out_safe = ret.step(None, t_cur, valid=False)
    assert out_safe.state == "SAFE_STAND" and out_safe.valid

    # 3) Mirror mode swaps raised left arm to robot's right arm
    ret_dir = CausalKinodynamicRetargeter(ROBOT_CFG, RETARGET_CFG, ctrl_cfg, cfg=CausalRetargetConfig(filter_preset="fast", mirror_mode=False))
    ret_mir = CausalKinodynamicRetargeter(ROBOT_CFG, RETARGET_CFG, ctrl_cfg, cfg=CausalRetargetConfig(filter_preset="fast", mirror_mode=True))
    k_left_up = _make_standing_smpl24(left_arm_raise=0.9, right_arm_raise=0.0)
    for i in range(10):
        out_dir = ret_dir.step(k_left_up, i * dt, valid=True)
        out_mir = ret_mir.step(k_left_up, i * dt, valid=True)
    l_arm_idx = [i for i, g in enumerate(ret_dir.joint_groups) if g == "left_arm"]
    r_arm_idx = [i for i, g in enumerate(ret_dir.joint_groups) if g == "right_arm"]
    # Direct mode moves left arm more than right; Mirror mode moves right arm more than left
    dir_l = float(np.linalg.norm(out_dir.qpos_xml[7:][l_arm_idx] - ret_dir.q_stand_xml[l_arm_idx]))
    dir_r = float(np.linalg.norm(out_dir.qpos_xml[7:][r_arm_idx] - ret_dir.q_stand_xml[r_arm_idx]))
    mir_l = float(np.linalg.norm(out_mir.qpos_xml[7:][l_arm_idx] - ret_mir.q_stand_xml[l_arm_idx]))
    mir_r = float(np.linalg.norm(out_mir.qpos_xml[7:][r_arm_idx] - ret_mir.q_stand_xml[r_arm_idx]))
    assert dir_l > dir_r and mir_r > mir_l


def test_build_streaming_filters_rejects_unknown_preset():
    with pytest.raises(ValueError, match="Unknown streaming filter preset"):
        build_streaming_filters(
            "invalid",  # type: ignore[arg-type]
            joint_groups=["left_leg"],
            pos_lo=np.array([-1.0]),
            pos_hi=np.array([1.0]),
            vel_max=np.array([5.0]),
            acc_max=np.array([20.0]),
        )


def test_simulated_video_and_skeleton_camera_streams(tmp_path):
    mp4_path = tmp_path / "sim_cam.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for i in range(30):
        frame = np.full((120, 160, 3), i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    with SimulatedVideoCameraStream(
        mp4_path,
        cfg=SimulatedCameraConfig(target_fps=15.0, max_frames=10, timestamp_jitter_ms=2.0, seed=11),
    ) as stream:
        packets = list(stream)
    assert len(packets) == 10
    ts = [p.timestamp_s for p in packets]
    assert all(ts[i + 1] > ts[i] for i in range(len(ts) - 1))
    assert packets[0].frame_bgr is not None and packets[0].frame_bgr.shape == (120, 160, 3)

    # Skeleton stream
    kpts = np.stack([_make_standing_smpl24(left_arm_raise=0.3 * math.sin(i * 0.2)) for i in range(25)], axis=0)
    hm = HumanMotionData(
        fps=30.0,
        model_type="smpl",
        root_transl=kpts[:, 0, :].astype(np.float32),
        global_orient=np.zeros((25, 3), dtype=np.float32),
        body_pose=np.zeros((25, 21, 3), dtype=np.float32),
        keypoints_3d=kpts.astype(np.float32),
    )
    with SimulatedSkeletonCameraStream(hm, cfg=SimulatedCameraConfig(max_frames=12)) as sstream:
        spackets = list(sstream)
    assert len(spackets) == 12
    assert spackets[0].kpts_24 is not None and spackets[0].kpts_24.shape == (24, 3)


def test_streaming_pipeline_matches_offline_outputs(tmp_path):
    n_frames = 45  # 1.5 seconds at 30 Hz
    kpts = np.stack([_make_standing_smpl24(left_arm_raise=0.45 * math.sin(i * 0.15)) for i in range(n_frames)], axis=0)
    hm = HumanMotionData(
        fps=30.0,
        model_type="smpl",
        root_transl=kpts[:, 0, :].astype(np.float32),
        global_orient=np.zeros((n_frames, 3), dtype=np.float32),
        body_pose=np.zeros((n_frames, 21, 3), dtype=np.float32),
        keypoints_3d=kpts.astype(np.float32),
        foot_contact=np.ones((n_frames, 2), dtype=np.float32),
    )
    motion_path = save_human_motion(hm, tmp_path / "stand_wave" / "motion.npz")

    rep = run_streaming_pipeline(
        motion_path=motion_path,
        cfg=StreamingPipelineConfig(
            filter_preset="balanced",
            runs_dir=tmp_path / "runs",
            experiment="test_streaming",
            render_video=False,
        ),
    )
    run_dir = Path(rep["run_dir"])
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "report.json").is_file()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "succeeded"

    # Offline-parity top-level report keys
    for key in (
        "run_id",
        "experiment",
        "vision_source",
        "robot",
        "outputs",
        "performance",
        "vision_metrics",
        "motion_fidelity",
        "retargeting_metrics",
        "physical_execution",
        "physics_rl_sim_metrics",
    ):
        assert key in report, f"Missing offline-parity report key: {key}"

    assert report["physical_execution"]["fell"] is False
    assert (run_dir / "vision/motion.npz").is_file()
    assert (run_dir / "retargeting/retargeted_motion.npz").is_file()
    assert (run_dir / "simulation/physical_motion.npz").is_file()
    assert (run_dir / "simulation/physical_motion.pkl").is_file()
    assert (run_dir / "simulation/sonic_motion_50fps.csv").is_file()
    assert (run_dir / "simulation/sim_physics_rl_preview.jpg").is_file()

    # All saved artifacts load cleanly with offline loaders
    loaded_hm = load_human_motion(run_dir / "vision/motion.npz")
    loaded_ref = load_robot_trajectory(run_dir / "retargeting/retargeted_motion.npz")
    loaded_phys = load_robot_trajectory(run_dir / "simulation/physical_motion.npz")
    loaded_pkl = load_trajectory_pkl(run_dir / "simulation/physical_motion.pkl")
    loaded_csv = load_sonic_csv(run_dir / "simulation/sonic_motion_50fps.csv")
    assert loaded_hm.keypoints_3d is not None and len(loaded_hm.keypoints_3d) == n_frames
    assert loaded_ref.dof_pos.shape == loaded_phys.dof_pos.shape
    assert loaded_pkl.dof_pos.shape == loaded_phys.dof_pos.shape
    assert loaded_csv.joint_pos.shape[0] >= loaded_ref.dof_pos.shape[0]


def test_causal_retargeter_zero_runaway_and_no_filter_windup():
    """Sustained walking + arm swing must stay velocity-bounded with no Huber filter lock-loss."""
    ctrl_cfg = load_control_config(CONTROL_CFG, ROBOT_CFG)
    rt = CausalKinodynamicRetargeter(
        ROBOT_CFG, RETARGET_CFG, ctrl_cfg, CausalRetargetConfig(filter_preset="balanced")
    )
    dt = 1.0 / 30.0
    xys = []
    for i in range(90):  # 3.0 s of forward walking + vigorous arm raising
        t = i * dt
        raise_l = 0.5 * (1.0 - math.cos(2.0 * math.pi * 0.6 * t))
        raise_r = 0.5 * (1.0 - math.cos(2.0 * math.pi * 0.6 * t + math.pi))
        k = _make_standing_smpl24(left_arm_raise=raise_l, right_arm_raise=raise_r)
        k[:, 0] += 0.45 * t  # steady 0.45 m/s forward walk along X
        out = rt.step(k, t)
        xys.append(out.qpos_xml[:2].copy())
    xys_arr = np.asarray(xys)
    vxy = np.linalg.norm(np.diff(xys_arr, axis=0) / dt, axis=1)
    assert float(np.max(vxy)) <= rt.cfg.max_planar_speed_m_s * 1.25
    assert float(np.linalg.norm(xys_arr[-1])) < 2.5
    # Verify filter never loses lock on moving wrist
    flt = ZeroLagAnisoHuberGate()
    errs = []
    for i in range(60):
        k = _make_standing_smpl24(left_arm_raise=0.5 * (1.0 - math.cos(0.15 * i)))
        k[:, 0] += 0.02 * i
        kf = flt.filter(k, dt)
        errs.append(float(np.linalg.norm(kf[20] - k[20])))
    assert max(errs) < 0.12

