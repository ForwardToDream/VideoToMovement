"""End-to-end causal streaming pipeline producing offline-identical outputs and reports.

Consumes a simulated camera stream (RGB video or 3D skeleton stream fed strictly one frame
at a time) through:
    CameraStream -> MediaPipePoseFrontend -> CausalKinodynamicRetargeter
                 -> LiveSonicReferenceBuffer -> 50 Hz StreamingSonicPolicy + 1000 Hz MuJoCo

Exports the exact same archive layout and artifacts as ``video_to_movement.pipeline``:
    runs/<experiment>/<run_id>/
      manifest.json
      report.json
      vision/motion.npz
      retargeting/retargeted_motion.npz
      simulation/physical_motion.npz
      simulation/physical_motion.pkl
      simulation/sonic_motion_50fps.csv
      simulation/sim_physics_rl_preview.jpg
      simulation/comparison.mp4          (when render_video=True)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import mujoco as mj
import numpy as np
import yaml

from video_to_movement.common import (
    HumanMotionData,
    RobotTrajectoryData,
    load_robot_config,
    quat_wxyz_to_xyzw,
    save_human_motion,
    save_robot_trajectory,
    save_trajectory_pkl,
    slice_robot_trajectory,
)
from video_to_movement.control import (
    add_standing_ramps_to_clip,
    build_sonic_motion_clip,
    load_control_config,
    save_sonic_csv,
)
from video_to_movement.evaluation import (
    PhysicsLimitAudit,
    compute_motion_fidelity,
    compute_rl_execution_metrics,
    compute_trajectory_metrics,
    compute_vision_metrics,
    save_evaluation_report,
)
from video_to_movement.simulation import render_four_panel_comparison, run_kinematic_playback

from .camera_stream import (
    SimulatedCameraConfig,
    SimulatedSkeletonCameraStream,
    SimulatedVideoCameraStream,
)
from .filters import FilterPreset
from .live_buffer import (
    LiveBufferConfig,
    LiveSonicReferenceBuffer,
    SonicRefFrame,
    StreamingSonicPolicy,
    quat_slerp_wxyz,
)
from .retargeter import CausalKinodynamicRetargeter, CausalRetargetConfig
from .vision import MediaPipePoseFrontend, MediaPipeVariant

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STREAMING_PIPELINE_CONFIG = _REPO_ROOT / "config/robots/roban_s17/pipeline_roban_s17.yaml"
_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@dataclass(frozen=True)
class StreamingPipelineConfig:
    """Configuration for a causal simulated-camera streaming pipeline run."""

    pipeline_config_path: Path = DEFAULT_STREAMING_PIPELINE_CONFIG
    filter_preset: FilterPreset = "balanced"
    vision_variant: MediaPipeVariant = "lite"
    vision_width: int = 640
    cursor_delay_s: float = 0.06
    mirror_mode: bool = False
    camera: SimulatedCameraConfig = SimulatedCameraConfig()
    render_video: bool = False
    runs_dir: Optional[Path] = None
    experiment: Optional[str] = None
    rl_policy: Optional[Path] = None
    n_ort_threads: int = 4


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _allocate_run_dir(runs_root: Path, experiment: str, stem: str) -> Path:
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "stream"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = runs_root / experiment
    base.mkdir(parents=True, exist_ok=True)
    cand = base / f"{ts}-{safe_stem}"
    idx = 2
    while cand.exists():
        cand = base / f"{ts}-{safe_stem}-{idx}"
        idx += 1
    cand.mkdir(parents=True, exist_ok=False)
    return cand


def _resolve_configs(pipeline_config_path: Path) -> tuple[str, Path, Dict[str, Path]]:
    raw = yaml.safe_load(pipeline_config_path.read_text(encoding="utf-8"))["pipeline"]
    exp_name = f"streaming_{raw['name']}"
    runs_dir = Path(raw.get("runs_dir", "runs"))
    if not runs_dir.is_absolute():
        runs_dir = (_REPO_ROOT / runs_dir).resolve()
    cfgs: Dict[str, Path] = {}
    for k, v in raw["configs"].items():
        p = Path(v)
        cfgs[k] = p if p.is_absolute() else (_REPO_ROOT / p).resolve()
    return exp_name, runs_dir, cfgs


def _foot_subtree_geoms(model: mj.MjModel, root_bid: int, floor_id: int) -> set[int]:
    subtree = {int(root_bid)}
    for b in range(model.nbody):
        cur = b
        while cur > 0:
            if cur in subtree:
                subtree.add(b)
                break
            cur = int(model.body_parentid[cur])
    return {
        g
        for g in range(model.ngeom)
        if g != floor_id
        and int(model.geom_bodyid[g]) in subtree
        and (model.geom_contype[g] > 0 or model.geom_conaffinity[g] > 0)
    }


def _detect_floor_contacts(
    data: mj.MjData,
    floor_id: int,
    l_geoms: set[int],
    r_geoms: set[int],
    dist_tol_m: float = 0.002,
) -> tuple[float, float]:
    ncon = int(data.ncon)
    if floor_id < 0 or ncon <= 0:
        return 0.0, 0.0
    dist = data.contact.dist[:ncon]
    g1 = data.contact.geom1[:ncon]
    g2 = data.contact.geom2[:ncon]
    l_hit = False
    r_hit = False
    for ci in range(ncon):
        if dist[ci] > dist_tol_m:
            continue
        a, b = int(g1[ci]), int(g2[ci])
        other = b if a == floor_id else (a if b == floor_id else -1)
        if other in l_geoms:
            l_hit = True
        elif other in r_geoms:
            r_hit = True
        if l_hit and r_hit:
            break
    return (1.0 if l_hit else 0.0), (1.0 if r_hit else 0.0)


def _self_penetration_m(geom_bodyid: np.ndarray, data: mj.MjData) -> float:
    ncon = int(data.ncon)
    if ncon <= 0:
        return 0.0
    dist = data.contact.dist[:ncon]
    if float(dist.min()) >= 0.0:
        return 0.0
    g1 = data.contact.geom1[:ncon]
    g2 = data.contact.geom2[:ncon]
    mask = (dist < 0.0) & (geom_bodyid[g1] > 0) & (geom_bodyid[g2] > 0)
    return float(-dist[mask].min()) if np.any(mask) else 0.0


def _base_tilt_rad(quat_wxyz: np.ndarray) -> float:
    mat = np.zeros(9, dtype=np.float64)
    mj.mju_quat2Mat(mat, quat_wxyz)
    return float(math.acos(max(-1.0, min(1.0, float(mat[8])))))


def _sample_causal_ref_qpos(
    qpos_buf: Deque[Tuple[float, np.ndarray, np.ndarray]],
    t_query: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate recorded causal ``(qpos_xml, foot_contact)`` at cursor time ``t_query``."""
    if t_query <= qpos_buf[0][0]:
        return qpos_buf[0][1].copy(), qpos_buf[0][2].copy()
    if t_query >= qpos_buf[-1][0]:
        return qpos_buf[-1][1].copy(), qpos_buf[-1][2].copy()
    lo, hi = 0, len(qpos_buf) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if qpos_buf[mid][0] < t_query:
            lo = mid
        else:
            hi = mid
    t0, q0, c0 = qpos_buf[lo]
    t1, q1, c1 = qpos_buf[hi]
    alpha = min(1.0, max(0.0, (t_query - t0) / max(t1 - t0, 1e-9)))
    q_out = (1.0 - alpha) * q0 + alpha * q1
    q_out[3:7] = quat_slerp_wxyz(q0[3:7], q1[3:7], alpha)
    c_out = (1.0 - alpha) * c0 + alpha * c1
    return q_out, c_out


def _build_execution_verdict(
    *,
    ref_traj: RobotTrajectoryData,
    sim_root_pos: np.ndarray,
    sim_root_rot_xyzw: np.ndarray,
    sim_dof_pos: np.ndarray,
    sim_dof_vel: np.ndarray,
    sim_com_pos: np.ndarray,
    foot_pos_l: np.ndarray,
    foot_pos_r: np.ndarray,
    sim_foot_contact: np.ndarray,
    torque_saturation_rate: float,
    survived_steps: int,
    total_steps: int,
    fell_at_step: int | None,
    worst_self_collision_mm: float,
    rl_actions: List[np.ndarray],
    ctrl_cfg,
    robot_cfg,
    policy_dt: float,
    resolved_rl_policy: Path,
    human_rl_fid: dict[str, Any] | None,
    physics_audit: PhysicsLimitAudit,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pos_min = np.asarray(ctrl_cfg.pos_min_xml, dtype=np.float64)
    pos_max = np.asarray(ctrl_cfg.pos_max_xml, dtype=np.float64)
    vel_max = np.array([float(j.get("vel_limit_rad_s", 8.0)) for j in robot_cfg.joints], dtype=np.float64)
    acc_max = np.array([float(j.get("acc_limit_rad_s2", 80.0)) for j in robot_cfg.joints], dtype=np.float64)

    rl_metrics = compute_rl_execution_metrics(
        ref_traj=ref_traj,
        sim_root_pos=sim_root_pos,
        sim_root_rot_xyzw=sim_root_rot_xyzw,
        sim_dof_pos=sim_dof_pos,
        sim_dof_vel=sim_dof_vel,
        sim_com_pos=sim_com_pos,
        foot_pos_l=foot_pos_l,
        foot_pos_r=foot_pos_r,
        torque_saturation_rate=torque_saturation_rate,
        survived_steps=survived_steps,
        total_steps=total_steps,
        fell_at_step=fell_at_step,
        joint_groups=[str(j.get("group", "")) for j in robot_cfg.joints],
        sim_foot_contact=sim_foot_contact,
        actions=rl_actions,
        physics_audit=physics_audit,
        pos_min=pos_min,
        pos_max=pos_max,
        vel_max=vel_max,
        acc_max=acc_max,
    )
    dof_rmse = rl_metrics["dof_tracking_rmse_rad"]
    upper_rmse = rl_metrics["upper_body_dof_rmse_rad"]
    rms_jerk = rl_metrics["rms_jerk_rad_s3"]
    acc_gt6 = rl_metrics["acc_power_above_6hz_ratio"]
    slip_val = rl_metrics.get("mean_foot_slip_per_step_m")
    pos_viol = rl_metrics.get("joint_limit_violation_rate")
    vel_viol = rl_metrics.get("vel_limit_violation_rate")
    acc_viol = rl_metrics.get("acc_limit_violation_rate")
    root_pos_err = rl_metrics.get("root_pos_err_m")
    final_root_xy_err = rl_metrics.get("final_root_xy_err_m")
    root_ori_err_deg = rl_metrics.get("root_ori_err_deg")

    forearm_l_deg = (
        ((human_rl_fid.get("left") or {}).get("forearm_direction_error_deg") or {}).get("mean")
        if isinstance(human_rl_fid, dict)
        else None
    )
    forearm_r_deg = (
        ((human_rl_fid.get("right") or {}).get("forearm_direction_error_deg") or {}).get("mean")
        if isinstance(human_rl_fid, dict)
        else None
    )
    knee_l_deg = (
        ((human_rl_fid.get("left") or {}).get("knee_angle_error_deg") or {}).get("mean")
        if isinstance(human_rl_fid, dict)
        else None
    )
    knee_r_deg = (
        ((human_rl_fid.get("right") or {}).get("knee_angle_error_deg") or {}).get("mean")
        if isinstance(human_rl_fid, dict)
        else None
    )
    torso_up_deg = (
        (human_rl_fid.get("torso_up_error_deg") or {}).get("mean")
        if isinstance(human_rl_fid, dict)
        else None
    )
    root_xy_range_ratio = (
        human_rl_fid.get("root_xy_range_ratio") if isinstance(human_rl_fid, dict) else None
    )
    root_xy_vel_corr = (
        human_rl_fid.get("root_xy_vel_corr") if isinstance(human_rl_fid, dict) else None
    )

    eq = ctrl_cfg.rl_tracker.execution_quality
    quality_violations: list[str] = []
    if dof_rmse is not None and float(dof_rmse) > eq.max_dof_tracking_rmse_rad:
        quality_violations.append("dof_tracking_rmse_rad")
    if upper_rmse is not None and float(upper_rmse) > eq.max_upper_body_rmse_rad:
        quality_violations.append("upper_body_dof_rmse_rad")
    if rms_jerk is not None and float(rms_jerk) > eq.max_rms_jerk_rad_s3:
        quality_violations.append("rms_jerk_rad_s3")
    if acc_gt6 is not None and float(acc_gt6) > eq.max_acc_power_above_6hz_ratio:
        quality_violations.append("acc_power_above_6hz_ratio")
    if slip_val is not None and float(slip_val) > eq.max_foot_slip_per_step_m:
        quality_violations.append("mean_foot_slip_per_step_m")
    if float(rl_metrics["torque_saturation_rate"]) > eq.max_torque_saturation_rate:
        quality_violations.append("torque_saturation_rate")
    if worst_self_collision_mm > eq.max_self_collision_mm:
        quality_violations.append("worst_self_collision_mm")
    if pos_viol is not None and float(pos_viol) > eq.max_joint_limit_violation_rate:
        quality_violations.append("joint_limit_violation_rate")
    if vel_viol is not None and float(vel_viol) > eq.max_vel_limit_violation_rate:
        quality_violations.append("vel_limit_violation_rate")
    if acc_viol is not None and float(acc_viol) > eq.max_acc_limit_violation_rate:
        quality_violations.append("acc_limit_violation_rate")
    if root_pos_err is not None and float(root_pos_err) > eq.max_root_pos_err_m:
        quality_violations.append("root_pos_err_m")
    if root_ori_err_deg is not None and float(root_ori_err_deg) > eq.max_root_ori_err_deg:
        quality_violations.append("root_ori_err_deg")
    if (
        (forearm_l_deg is not None and float(forearm_l_deg) > eq.max_forearm_direction_err_deg)
        or (forearm_r_deg is not None and float(forearm_r_deg) > eq.max_forearm_direction_err_deg)
    ):
        quality_violations.append("forearm_direction_error_deg")
    if torso_up_deg is not None and float(torso_up_deg) > eq.max_torso_up_err_deg:
        quality_violations.append("torso_up_error_deg")

    exec_status = (
        "failed_fall"
        if fell_at_step is not None
        else ("passed" if not quality_violations else "degraded")
    )
    rl_metrics_report: dict[str, Any] = {
        **rl_metrics,
        "worst_self_collision_mm": worst_self_collision_mm,
        "sim_dt_s": ctrl_cfg.sim_dt,
        "control_dt_s": ctrl_cfg.control_dt,
        "policy_dt_s": policy_dt,
        "policy_checkpoint": str(resolved_rl_policy),
        "human_to_rl_execution": human_rl_fid,
    }
    physical_execution: dict[str, Any] = {
        "controller": "streaming_sonic",
        "status": exec_status,
        "fell": fell_at_step is not None,
        "fell_at_step": fell_at_step,
        "survived_steps": int(survived_steps),
        "total_steps": int(total_steps),
        "episode_survival_ratio": float(rl_metrics["episode_survival_ratio"]),
        "dof_tracking_rmse_rad": float(dof_rmse) if dof_rmse is not None else None,
        "upper_body_dof_rmse_rad": upper_rmse,
        "root_pos_err_m": root_pos_err,
        "final_root_xy_err_m": final_root_xy_err,
        "root_ori_err_deg": root_ori_err_deg,
        "forearm_err_l_deg": float(forearm_l_deg) if forearm_l_deg is not None else None,
        "forearm_err_r_deg": float(forearm_r_deg) if forearm_r_deg is not None else None,
        "knee_err_l_deg": float(knee_l_deg) if knee_l_deg is not None else None,
        "knee_err_r_deg": float(knee_r_deg) if knee_r_deg is not None else None,
        "torso_up_err_deg": float(torso_up_deg) if torso_up_deg is not None else None,
        "root_xy_range_ratio": float(root_xy_range_ratio) if root_xy_range_ratio is not None else None,
        "root_xy_vel_corr": float(root_xy_vel_corr) if root_xy_vel_corr is not None else None,
        "rms_jerk_rad_s3": rms_jerk,
        "acc_power_above_6hz_ratio": acc_gt6,
        "action_da_rms": rl_metrics["action_da_rms"],
        "mean_foot_slip_per_step_m": slip_val,
        "touchdown_slip_p95_m": rl_metrics["touchdown_slip_p95_m"],
        "worst_05s_foot_slip_m": rl_metrics["worst_05s_foot_slip_m"],
        "contact_chatter_per_min": rl_metrics["contact_chatter_per_min"],
        "touchdown_leg_jerk_p95_rad_s3": rl_metrics["touchdown_leg_jerk_p95_rad_s3"],
        "top3_slip_times_s": rl_metrics["top3_slip_times_s"],
        "foot_contact_source": rl_metrics["foot_contact_source"],
        "foot_contact_agreement_rate": rl_metrics["foot_contact_agreement_rate"],
        "torque_saturation_rate": float(rl_metrics["torque_saturation_rate"]),
        "worst_self_collision_mm": worst_self_collision_mm,
        "joint_limit_violation_rate": pos_viol,
        "vel_limit_violation_rate": vel_viol,
        "acc_limit_violation_rate": acc_viol,
        "quality_violations": quality_violations,
        "policy_checkpoint": str(resolved_rl_policy),
    }
    return rl_metrics_report, physical_execution


def run_streaming_pipeline(
    *,
    video_path: str | Path | None = None,
    motion_path: str | Path | None = None,
    cfg: StreamingPipelineConfig | None = None,
) -> Dict[str, Any]:
    """Run strictly-causal simulated-camera streaming pipeline with offline-identical archive outputs."""
    if (video_path is None) == (motion_path is None):
        raise ValueError("Provide exactly one of video_path or motion_path.")
    scfg = cfg or StreamingPipelineConfig()

    default_exp, default_runs, cfgs = _resolve_configs(Path(scfg.pipeline_config_path))
    experiment_name = scfg.experiment or default_exp
    runs_root = Path(scfg.runs_dir) if scfg.runs_dir is not None else default_runs

    src_video = Path(video_path) if video_path is not None else None
    src_motion = Path(motion_path) if motion_path is not None else None
    stem = src_video.stem if src_video is not None else (
        src_motion.parent.name if src_motion.name == "motion.npz" else src_motion.stem  # type: ignore[union-attr]
    )

    run_dir = _allocate_run_dir(runs_root, experiment_name, stem)
    vision_dir = run_dir / "vision"
    retarget_dir = run_dir / "retargeting"
    sim_dir = run_dir / "simulation"
    for d in (vision_dir, retarget_dir, sim_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "mode": "streaming_causal",
        "run_id": run_dir.name,
        "experiment": experiment_name,
        "status": "running",
        "started_at": _utc_timestamp(),
        "input_video": str(src_video) if src_video is not None else None,
        "input_motion": str(src_motion) if src_motion is not None else None,
        "filter_preset": scfg.filter_preset,
        "cursor_delay_s": float(scfg.cursor_delay_s),
        "mirror_mode": bool(scfg.mirror_mode),
        "configs": {k: str(v) for k, v in cfgs.items()},
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        report = _execute_streaming_run(
            src_video=src_video,
            src_motion=src_motion,
            cfgs=cfgs,
            scfg=scfg,
            run_dir=run_dir,
            vision_dir=vision_dir,
            retarget_dir=retarget_dir,
            sim_dir=sim_dir,
        )
        report.update(run_id=run_dir.name, experiment=experiment_name)
        save_evaluation_report(report, run_dir / "report.json")
    except BaseException as exc:
        manifest.update(
            status="failed",
            finished_at=_utc_timestamp(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        raise

    manifest.update(status="succeeded", finished_at=_utc_timestamp(), report="report.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {**report, "run_dir": str(run_dir)}


def _execute_streaming_run(
    *,
    src_video: Path | None,
    src_motion: Path | None,
    cfgs: Dict[str, Path],
    scfg: StreamingPipelineConfig,
    run_dir: Path,
    vision_dir: Path,
    retarget_dir: Path,
    sim_dir: Path,
) -> Dict[str, Any]:
    t_total_start = time.perf_counter()
    robot_cfg = load_robot_config(cfgs["robot"])
    ctrl_cfg = load_control_config(cfgs["control"], cfgs["robot"])
    geom = robot_cfg.kinodynamic_geometry
    assert geom is not None and robot_cfg.xml_order is not None

    resolved_rl_policy = Path(scfg.rl_policy) if scfg.rl_policy is not None else ctrl_cfg.rl_policy_checkpoint
    if resolved_rl_policy is None or not Path(resolved_rl_policy).is_file():
        raise FileNotFoundError(f"SONIC ONNX policy checkpoint not found: {resolved_rl_policy}")

    policy = StreamingSonicPolicy(resolved_rl_policy, ctrl_cfg, n_ort_threads=scfg.n_ort_threads)
    retargeter = CausalKinodynamicRetargeter(
        cfgs["robot"],
        cfgs["retargeting"],
        ctrl_cfg,
        cfg=CausalRetargetConfig(filter_preset=scfg.filter_preset, mirror_mode=scfg.mirror_mode),
    )
    buf = LiveSonicReferenceBuffer(
        LiveBufferConfig(
            policy_dt=policy.policy_dt,
            cursor_delay_s=float(scfg.cursor_delay_s),
            extrapolation_mode="clamp",
        ),
        jpos_lo_pol=retargeter.pos_lo_pol,
        jpos_hi_pol=retargeter.pos_hi_pol,
    )

    model = mj.MjModel.from_xml_path(str(ctrl_cfg.mjcf_xml))
    model.opt.timestep = float(ctrl_cfg.sim_dt)
    data = mj.MjData(model)
    n_dof = len(robot_cfg.xml_order)
    n_act = int(model.nu)
    policy_dt = float(policy.policy_dt)
    substeps = max(1, int(round(policy_dt / float(ctrl_cfg.sim_dt))))

    sonic_cfg = ctrl_cfg.rl_tracker.sonic
    head_kp, head_kd, head_lim = sonic_cfg.head_pd_kp, sonic_cfg.head_pd_kd, sonic_cfg.head_torque_limit_nm
    b_lfoot = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, geom.foot_bodies[0])
    b_rfoot = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, geom.foot_bodies[1])
    b_root = int(model.body_rootid[mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, geom.pelvis_body)])
    floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    l_foot_geoms = _foot_subtree_geoms(model, b_lfoot, floor_id)
    r_foot_geoms = _foot_subtree_geoms(model, b_rfoot, floor_id)
    geom_bodyid = np.asarray(model.geom_bodyid, dtype=np.int32)
    rl_audit = PhysicsLimitAudit(robot_cfg)

    frontend: Optional[MediaPipePoseFrontend] = None
    if src_video is not None:
        stream = SimulatedVideoCameraStream(src_video, cfg=scfg.camera)
        frontend = MediaPipePoseFrontend(variant=scfg.vision_variant, input_width=scfg.vision_width)
    else:
        assert src_motion is not None
        stream = SimulatedSkeletonCameraStream(src_motion, cfg=scfg.camera)

    # Recorded causal traces
    cam_kpts: List[np.ndarray] = []
    cam_contacts: List[np.ndarray] = []
    cam_timestamps: List[float] = []
    qpos_history: Deque[Tuple[float, np.ndarray, np.ndarray]] = deque()

    ref_root_pos_list: List[np.ndarray] = []
    ref_root_rot_list: List[np.ndarray] = []
    ref_dof_pos_list: List[np.ndarray] = []
    ref_foot_contact_list: List[np.ndarray] = []

    sim_root_pos_list: List[np.ndarray] = []
    sim_root_rot_list: List[np.ndarray] = []
    sim_dof_pos_list: List[np.ndarray] = []
    sim_dof_vel_list: List[np.ndarray] = []
    sim_com_pos_list: List[np.ndarray] = []
    foot_pos_l_list: List[np.ndarray] = []
    foot_pos_r_list: List[np.ndarray] = []
    sim_contact_list: List[np.ndarray] = []
    rl_actions: List[np.ndarray] = []

    vision_ms_list: List[float] = []
    retarget_ms_list: List[float] = []
    policy_ms_list: List[float] = []

    sim_initialized = False
    next_sim_t = 0.0
    fell_at_step: Optional[int] = None
    survived_steps = 0
    total_sat_count = 0
    total_ctrl_count = 0
    worst_self_pen_m = 0.0
    last_valid_kpts: Optional[np.ndarray] = None

    def _record_sim_state(q_ref_xml: np.ndarray, c_ref: np.ndarray) -> None:
        nonlocal survived_steps
        mj.mj_comPos(model, data)
        ref_root_pos_list.append(q_ref_xml[:3].copy())
        ref_root_rot_list.append(quat_wxyz_to_xyzw(q_ref_xml[3:7]))
        ref_dof_pos_list.append(q_ref_xml[7 : 7 + n_dof].copy())
        ref_foot_contact_list.append(c_ref.copy())

        sim_root_pos_list.append(data.qpos[:3].copy())
        sim_root_rot_list.append(quat_wxyz_to_xyzw(data.qpos[3:7]))
        sim_dof_pos_list.append(data.qpos[7 : 7 + n_dof].copy())
        sim_dof_vel_list.append(data.qvel[6 : 6 + n_dof].copy())
        sim_com_pos_list.append(data.subtree_com[b_root].copy())
        foot_pos_l_list.append(data.xpos[b_lfoot].copy())
        foot_pos_r_list.append(data.xpos[b_rfoot].copy())
        lc, rc = _detect_floor_contacts(data, floor_id, l_foot_geoms, r_foot_geoms)
        sim_contact_list.append(np.array([lc, rc], dtype=np.float32))
        if fell_at_step is None:
            survived_steps = len(sim_dof_pos_list)

    try:
        with stream:
            for cframe in stream:
                t_cam = float(cframe.timestamp_s)
                if frontend is not None:
                    assert cframe.frame_bgr is not None
                    vres = frontend.infer(cframe.frame_bgr, t_cam)
                    k_in, c_in, v_ok = vres.kpts_24, vres.kpts_conf, vres.valid
                    vision_ms_list.append(float(vres.latency_ms))
                else:
                    k_in, c_in, v_ok = cframe.kpts_24, cframe.kpts_conf, cframe.valid
                    vision_ms_list.append(0.0)

                sout = retargeter.step(k_in, t_cam, valid=v_ok, kpts_conf=c_in)
                retarget_ms_list.append(float(sout.compute_ms))

                if k_in is not None and v_ok:
                    last_valid_kpts = k_in.copy()
                if last_valid_kpts is not None:
                    cam_kpts.append(last_valid_kpts.copy())
                    cam_contacts.append(sout.foot_contact.astype(np.float32))
                    cam_timestamps.append(t_cam)

                if not sout.valid:
                    continue

                if not sim_initialized:
                    mj.mj_resetData(model, data)
                    data.qpos[: 7 + n_dof] = sout.qpos_xml
                    mj.mj_forward(model, data)
                    policy.reset(sout.qpos_xml[7 : 7 + n_dof])
                    rl_audit.observe(
                        data.qpos[7 : 7 + n_dof][None, :],
                        data.qvel[6 : 6 + n_dof][None, :],
                        float(ctrl_cfg.sim_dt),
                    )
                    pre_n = max(4, int(math.ceil((buf.cfg.cursor_delay_s + 0.08) / policy_dt)))
                    for k in range(pre_n, -1, -1):
                        tk = t_cam - k * policy_dt
                        zero_f = SonicRefFrame(
                            pos=sout.sonic_frame.pos.copy(),
                            quat=sout.sonic_frame.quat.copy(),
                            jpos=sout.sonic_frame.jpos.copy(),
                            jvel=np.zeros_like(sout.sonic_frame.jvel),
                        )
                        buf.push(tk, zero_f, valid=True, calibrated=True, epoch=1)
                        qpos_history.append((tk, sout.qpos_xml.copy(), sout.foot_contact.copy()))

                    _record_sim_state(sout.qpos_xml, sout.foot_contact)
                    next_sim_t = t_cam + policy_dt
                    sim_initialized = True
                    continue

                buf.push(t_cam, sout.sonic_frame, valid=True, calibrated=True, epoch=1)
                qpos_history.append((t_cam, sout.qpos_xml.copy(), sout.foot_contact.copy()))
                while len(qpos_history) > 4 and (t_cam - qpos_history[0][0]) > (buf.cfg.buffer_capacity_s + 0.5):
                    qpos_history.popleft()

                # Advance 50 Hz SONIC + 1000 Hz MuJoCo strictly up to current simulated camera clock t_cam
                while next_sim_t <= t_cam + 1e-9:
                    window, _ = buf.sample_window(next_sim_t, policy.future_steps)
                    t_p0 = time.perf_counter()
                    act = policy.step_policy(data.qpos, data.qvel, window)
                    policy_ms_list.append((time.perf_counter() - t_p0) * 1000.0)
                    rl_actions.append(act.copy())

                    sub_q = np.empty((substeps, n_dof), dtype=np.float64)
                    sub_qd = np.empty((substeps, n_dof), dtype=np.float64)
                    for si in range(substeps):
                        tau, sat = policy.compute_pd_torques(data.qpos, data.qvel)
                        data.ctrl[: len(tau)] = tau
                        if n_act > len(tau):
                            n_p = n_act - len(tau)
                            hq = data.qpos[7 + n_dof : 7 + n_dof + n_p]
                            hv = data.qvel[6 + n_dof : 6 + n_dof + n_p]
                            data.ctrl[len(tau) :] = np.clip(-head_kp * hq - head_kd * hv, -head_lim, head_lim)
                        mj.mj_step(model, data)
                        sub_q[si] = data.qpos[7 : 7 + n_dof]
                        sub_qd[si] = data.qvel[6 : 6 + n_dof]
                        if fell_at_step is None:
                            total_sat_count += int(np.count_nonzero(sat))
                            total_ctrl_count += int(sat.size)
                            worst_self_pen_m = max(worst_self_pen_m, _self_penetration_m(geom_bodyid, data))

                    step_idx = len(sim_dof_pos_list)
                    is_fallen = (
                        float(data.qpos[2]) < float(ctrl_cfg.fall_min_base_height_m)
                        or _base_tilt_rad(data.qpos[3:7]) > float(ctrl_cfg.fall_max_roll_pitch_rad)
                    )
                    if fell_at_step is None and is_fallen:
                        fell_at_step = step_idx
                    if fell_at_step is None:
                        rl_audit.observe(sub_q, sub_qd, float(ctrl_cfg.sim_dt))

                    cursor_t = next_sim_t - float(scfg.cursor_delay_s)
                    q_ref_c, c_ref_c = _sample_causal_ref_qpos(qpos_history, cursor_t)
                    _record_sim_state(q_ref_c, c_ref_c)
                    next_sim_t += policy_dt
    finally:
        if frontend is not None:
            frontend.close()

    if not sim_initialized or len(sim_dof_pos_list) < 2:
        raise RuntimeError("Streaming pipeline received fewer than 2 valid calibrated frames.")

    # 1. Save causal vision HumanMotionData (vision/motion.npz)
    cam_fps = float(stream.effective_fps)
    kpts_arr = np.asarray(cam_kpts, dtype=np.float32)
    human_motion = HumanMotionData(
        fps=cam_fps,
        model_type="smpl",
        root_transl=kpts_arr[:, 0, :].copy(),
        global_orient=np.zeros((len(kpts_arr), 3), dtype=np.float32),
        body_pose=np.zeros((len(kpts_arr), 21, 3), dtype=np.float32),
        keypoints_3d=kpts_arr,
        foot_contact=np.asarray(cam_contacts, dtype=np.float32),
        metadata={
            "backend": f"streaming_mediapipe_{scfg.vision_variant}" if src_video is not None else "streaming_skeleton",
            "streaming_causal": True,
            "source_video": str(src_video) if src_video is not None else None,
            "source_motion": str(src_motion) if src_motion is not None else None,
        },
    )
    vision_motion_npz = save_human_motion(human_motion, vision_dir / "motion.npz")

    # 2. Save causal 50 Hz retargeted reference trajectory (retargeting/retargeted_motion.npz)
    sim_fps = 1.0 / policy_dt
    ref_dof = np.asarray(ref_dof_pos_list, dtype=np.float32)
    ref_vel = np.gradient(ref_dof, policy_dt, axis=0).astype(np.float32)
    ref_acc = np.gradient(ref_vel, policy_dt, axis=0).astype(np.float32)
    retargeted_traj = RobotTrajectoryData(
        robot_name=ctrl_cfg.robot,
        fps=sim_fps,
        root_pos=np.asarray(ref_root_pos_list, dtype=np.float32),
        root_rot=np.asarray(ref_root_rot_list, dtype=np.float32),
        dof_pos=ref_dof,
        joint_names=list(robot_cfg.xml_order),
        quat_order="xyzw",
        dof_vel=ref_vel,
        dof_acc=ref_acc,
        foot_contact=np.asarray(ref_foot_contact_list, dtype=np.float32),
        metadata={
            "streaming_causal": True,
            "filter_preset": scfg.filter_preset,
            "cursor_delay_s": float(scfg.cursor_delay_s),
            "mirror_mode": bool(scfg.mirror_mode),
        },
    )
    retargeted_npz = save_robot_trajectory(retargeted_traj, retarget_dir / "retargeted_motion.npz")

    # 3. Assemble closed-loop physical execution trajectory (offline-identical schema)
    sim_root_pos = np.asarray(sim_root_pos_list, dtype=np.float32)
    sim_root_rot_xyzw = np.asarray(sim_root_rot_list, dtype=np.float32)
    sim_dof_pos = np.asarray(sim_dof_pos_list, dtype=np.float32)
    sim_dof_vel = np.asarray(sim_dof_vel_list, dtype=np.float32)
    sim_com_pos = np.asarray(sim_com_pos_list, dtype=np.float32)
    foot_pos_l = np.asarray(foot_pos_l_list, dtype=np.float32)
    foot_pos_r = np.asarray(foot_pos_r_list, dtype=np.float32)
    sim_foot_contact = np.asarray(sim_contact_list, dtype=np.float32)
    total_steps = len(sim_dof_pos)
    torque_sat_rate = float(total_sat_count / max(total_ctrl_count, 1))
    worst_self_collision_mm = float(worst_self_pen_m * 1000.0)

    rl_exec_traj = RobotTrajectoryData(
        robot_name=ctrl_cfg.robot,
        fps=sim_fps,
        root_pos=sim_root_pos,
        root_rot=sim_root_rot_xyzw,
        dof_pos=sim_dof_pos,
        joint_names=list(robot_cfg.xml_order),
        quat_order="xyzw",
        dof_vel=sim_dof_vel,
        foot_contact=sim_foot_contact,
        metadata={
            "controller": "streaming_sonic",
            "streaming_causal": True,
            "filter_preset": scfg.filter_preset,
            "cursor_delay_s": float(scfg.cursor_delay_s),
            "policy_checkpoint": str(resolved_rl_policy),
        },
    )

    # 4. Quantitative evaluation (reusing exact offline evaluation functions)
    rl_survived_full = survived_steps >= total_steps
    fidelity_all = compute_motion_fidelity(
        human_motion,
        retargeted_traj,
        retargeted_traj,
        cfgs["robot"],
        extra={"rl_executed": rl_exec_traj} if rl_survived_full else None,
    )
    if rl_survived_full:
        human_rl_fid = (
            fidelity_all.pop("rl_executed", None) if fidelity_all.get("status") == "measured" else None
        )
    elif survived_steps > 0:
        rl_surv = slice_robot_trajectory(rl_exec_traj, 0, int(survived_steps))
        rl_fid_only = compute_motion_fidelity(human_motion, None, rl_surv, cfgs["robot"])
        human_rl_fid = rl_fid_only["optimized"] if rl_fid_only.get("status") == "measured" else None
    else:
        human_rl_fid = None

    rl_metrics_report, physical_execution = _build_execution_verdict(
        ref_traj=retargeted_traj,
        sim_root_pos=sim_root_pos,
        sim_root_rot_xyzw=sim_root_rot_xyzw,
        sim_dof_pos=sim_dof_pos,
        sim_dof_vel=sim_dof_vel,
        sim_com_pos=sim_com_pos,
        foot_pos_l=foot_pos_l,
        foot_pos_r=foot_pos_r,
        sim_foot_contact=sim_foot_contact,
        torque_saturation_rate=torque_sat_rate,
        survived_steps=survived_steps,
        total_steps=total_steps,
        fell_at_step=fell_at_step,
        worst_self_collision_mm=worst_self_collision_mm,
        rl_actions=rl_actions,
        ctrl_cfg=ctrl_cfg,
        robot_cfg=robot_cfg,
        policy_dt=policy_dt,
        resolved_rl_policy=Path(resolved_rl_policy),
        human_rl_fid=human_rl_fid,
        physics_audit=rl_audit,
    )
    rl_exec_traj.metadata["physical_execution"] = dict(physical_execution)

    # 5. Export physical_motion.npz/.pkl, sonic_motion_50fps.csv, preview JPG, and optional 4-panel comparison.mp4
    final_motion_npz: Optional[Path] = None
    final_motion_pkl: Optional[Path] = None
    sonic_motion_csv: Optional[Path] = None
    rl_rollout_raw_npz: Optional[Path] = None
    if fell_at_step is None:
        final_motion_npz = save_robot_trajectory(rl_exec_traj, sim_dir / "physical_motion.npz")
        final_motion_pkl = save_trajectory_pkl(rl_exec_traj, sim_dir / "physical_motion.pkl")
        if sonic_cfg.csv_export_enabled:
            deploy_clip = build_sonic_motion_clip(
                retargeted_traj,
                ctrl_cfg,
                name=run_dir.name,
                add_standing_ramps=False,
            )
            if sonic_cfg.standing_ramps.enabled:
                deploy_clip = add_standing_ramps_to_clip(deploy_clip, ctrl_cfg)
            sonic_motion_csv = save_sonic_csv(
                deploy_clip,
                sim_dir / "sonic_motion_50fps.csv",
                delimiter=sonic_cfg.csv_export_delimiter,
            )
    else:
        rl_rollout_raw_npz = save_robot_trajectory(rl_exec_traj, sim_dir / "rl_rollout_failed.npz")

    comparison_video_path: Optional[Path] = None
    sim_preview_path: Optional[Path] = None
    with tempfile.TemporaryDirectory(prefix="v2m_stream_render_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        rl_tmp = tmp_dir / "rl"
        rl_tmp.mkdir(parents=True, exist_ok=True)
        rl_pb = run_kinematic_playback(
            traj=rl_exec_traj,
            mjcf_xml=ctrl_cfg.mjcf_xml,
            output_dir=rl_tmp,
            render_preview=True,
            render_video=scfg.render_video,
            camera_distance=ctrl_cfg.camera_distance,
            hud_label="4. Streaming SONIC",
            foot_bodies=geom.foot_bodies,
            transcode_h264=False,
        )
        if rl_pb.preview_image_path is not None:
            dst_prev = sim_dir / "sim_physics_rl_preview.jpg"
            shutil.copyfile(rl_pb.preview_image_path, dst_prev)
            sim_preview_path = dst_prev

        if scfg.render_video and rl_pb.video_path is not None:
            kin_tmp = tmp_dir / "kin"
            kin_tmp.mkdir(parents=True, exist_ok=True)
            kin_pb = run_kinematic_playback(
                traj=retargeted_traj,
                mjcf_xml=ctrl_cfg.mjcf_xml,
                output_dir=kin_tmp,
                render_preview=False,
                render_video=True,
                camera_distance=ctrl_cfg.camera_distance,
                hud_label="3. Causal Ref",
                foot_bodies=geom.foot_bodies,
                transcode_h264=False,
            )
            if kin_pb.video_path is not None:
                comparison_video_path = render_four_panel_comparison(
                    kinematic_video=kin_pb.video_path,
                    rl_video=rl_pb.video_path,
                    source_video=src_video,
                    human_motion=human_motion,
                    out_path=sim_dir / "comparison.mp4",
                    titles=(
                        "1. Camera Input",
                        "2. Causal 3D Pose",
                        "3. Causal Kinematic Ref",
                        "4. Streaming SONIC Physics",
                    ),
                )

    # 6. Metrics & performance report (offline-compatible schema + streaming latency telemetry)
    pos_min = np.asarray(ctrl_cfg.pos_min_xml, dtype=np.float64)
    pos_max = np.asarray(ctrl_cfg.pos_max_xml, dtype=np.float64)
    vel_max = np.array([float(j.get("vel_limit_rad_s", 8.0)) for j in robot_cfg.joints], dtype=np.float64)
    acc_max = np.array([float(j.get("acc_limit_rad_s2", 80.0)) for j in robot_cfg.joints], dtype=np.float64)
    vision_metrics = compute_vision_metrics(human_motion)
    retarget_metrics = compute_trajectory_metrics(
        retargeted_traj, pos_min=pos_min, pos_max=pos_max, vel_max=vel_max, acc_max=acc_max
    )

    total_time_s = time.perf_counter() - t_total_start
    motion_duration_s = float(max(total_steps - 1, 1)) / sim_fps
    vis_mean_ms = float(np.mean(vision_ms_list)) if vision_ms_list else 0.0
    ret_mean_ms = float(np.mean(retarget_ms_list)) if retarget_ms_list else 0.0
    pol_mean_ms = float(np.mean(policy_ms_list)) if policy_ms_list else 0.0
    outputs = {
        "vision_motion_npz": vision_motion_npz,
        "retargeted_motion_npz": retargeted_npz,
        "sim_preview": sim_preview_path,
        "comparison_video": comparison_video_path,
        "final_motion_npz": final_motion_npz,
        "final_motion_pkl": final_motion_pkl,
        "sonic_motion_csv": sonic_motion_csv,
        "rl_rollout_raw_npz": rl_rollout_raw_npz,
    }
    performance: Dict[str, Any] = {
        "motion_duration_s": motion_duration_s,
        "vision_mean_ms": vis_mean_ms,
        "retarget_mean_ms": ret_mean_ms,
        "retargeting_fps": 1000.0 / max(ret_mean_ms, 1e-6),
        "policy_step_mean_ms": pol_mean_ms,
        "policy_step_p95_ms": float(np.percentile(policy_ms_list, 95.0)) if policy_ms_list else None,
        "cursor_delay_ms": float(scfg.cursor_delay_s * 1000.0),
        "e2e_latency_ms": vis_mean_ms + ret_mean_ms + float(scfg.cursor_delay_s * 1000.0),
        "total_time_s": total_time_s,
        "total_rtf": total_time_s / max(motion_duration_s, 1e-6),
    }

    return {
        "video": str(src_video) if src_video is not None else None,
        "vision_source": {
            "mode": "streaming_simulated_camera",
            "input_kind": "rgb_video" if src_video is not None else "skeleton_motion",
            "backend": human_motion.metadata["backend"],
            "filter_preset": scfg.filter_preset,
            "cursor_delay_s": float(scfg.cursor_delay_s),
            "mirror_mode": bool(scfg.mirror_mode),
        },
        "robot": ctrl_cfg.robot,
        "outputs": {
            key: path.relative_to(run_dir).as_posix() if path is not None else None
            for key, path in outputs.items()
        },
        "performance": performance,
        "vision_metrics": vision_metrics,
        "motion_fidelity": fidelity_all,
        "retargeting_metrics": retarget_metrics,
        "physical_execution": physical_execution,
        "physics_rl_sim_metrics": rl_metrics_report,
    }


def _discover_inputs(target: Path, *, is_video: bool) -> List[Path]:
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Input path not found: {target}")
    if is_video:
        return sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES)
    return sorted(target.rglob("motion.npz"))


def run_streaming_batch(
    *,
    video_target: str | Path | None = None,
    motion_target: str | Path | None = None,
    cfg: StreamingPipelineConfig | None = None,
    continue_on_error: bool = True,
) -> Dict[str, Any]:
    """Run causal simulated-camera streaming pipeline across a directory of videos or motions."""
    if (video_target is None) == (motion_target is None):
        raise ValueError("Provide exactly one of video_target or motion_target.")
    scfg = cfg or StreamingPipelineConfig()
    is_video = video_target is not None
    items = _discover_inputs(Path(video_target if is_video else motion_target), is_video=is_video)  # type: ignore[arg-type]
    if not items:
        raise ValueError(f"No inputs found under {video_target or motion_target}")

    default_exp, default_runs, _ = _resolve_configs(Path(scfg.pipeline_config_path))
    experiment_name = scfg.experiment or default_exp
    runs_root = Path(scfg.runs_dir) if scfg.runs_dir is not None else default_runs

    results: List[Dict[str, Any]] = []
    for item in items:
        clip = item.parent.name if item.name == "motion.npz" else item.stem
        try:
            rep = run_streaming_pipeline(
                video_path=item if is_video else None,
                motion_path=item if not is_video else None,
                cfg=scfg,
            )
            pe = rep.get("physical_execution") or {}
            perf = rep.get("performance") or {}
            results.append(
                {
                    "clip": clip,
                    "status": "succeeded",
                    "run_id": rep["run_id"],
                    "run_dir": rep["run_dir"],
                    "physical_execution": pe,
                    "performance": perf,
                }
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            results.append(
                {
                    "clip": clip,
                    "status": "failed",
                    "input": str(item),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    summary = {
        "schema_version": 1,
        "mode": "streaming_causal_video" if is_video else "streaming_causal_motion",
        "experiment": experiment_name,
        "total": len(results),
        "succeeded": sum(1 for r in results if r["status"] == "succeeded"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "created_at": _utc_timestamp(),
        "runs": results,
    }
    exp_dir = runs_root / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = exp_dir / f"batch-{ts}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {**summary, "summary_path": str(out_path)}
