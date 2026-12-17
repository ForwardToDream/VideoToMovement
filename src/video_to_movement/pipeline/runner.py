"""End-to-end orchestrator: RGB Dance Video / Cached Vision Motion -> Retargeting -> Trajectory Opt -> Control/Sim -> Evaluation."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Dict

import numpy as np
import yaml

from video_to_movement.common import (
    RobotTrajectoryData,
    load_robot_config,
    save_robot_trajectory,
    save_trajectory_pkl,
    slice_robot_trajectory,
)
from video_to_movement.control import (
    JointPDController,
    SonicMotionTrackingController,
    add_standing_ramps_to_clip,
    build_sonic_motion_clip,
    load_control_config,
    refine_sonic_clip_ilc,
    save_sonic_csv,
)
from video_to_movement.evaluation import (
    PhysicsLimitAudit,
    compute_motion_fidelity,
    compute_rl_execution_metrics,
    compute_tracking_and_stability_metrics,
    compute_trajectory_metrics,
    compute_vision_metrics,
    save_evaluation_report,
)
from video_to_movement.retargeting import (
    extract_canonical_targets,
    load_retargeting_config,
    retarget_human_motion,
)
from video_to_movement.simulation import (
    render_four_panel_comparison,
    run_kinematic_playback,
    run_physics_rollout,
)
from video_to_movement.trajectory_opt import (
    load_robot_limits,
    optimize_trajectory,
)
from video_to_movement.vision import (
    DEFAULT_VISION_STORE,
    SAM3DBODY_BACKEND,
    discover_videos,
    discover_vision_motions,
    extract_human_motion,
    is_postprocess_current,
    load_cached_vision_bvh,
    load_cached_vision_motion,
    load_human_motion,
    load_vision_config,
    read_vision_meta,
    repostprocess_cached_bvh,
    resolve_source_video_for_motion,
    save_vision_cache_entry,
    vision_entry_dir,
)

from .run_storage import (
    code_info,
    reserve_run,
    save_manifest,
    snapshot_configs,
    source_info,
    timestamp,
)

DEFAULT_PIPELINE_CONFIG = Path("config/robots/roban_s17/pipeline_roban_s17.yaml")


def _materialize_vision_artifacts(
    src_motion: Path,
    entry_dir: Path,
    human_dir: Path,
    artifacts: dict[str, Path],
) -> None:
    """Copy reusable vision entry files into run_dir/vision for self-contained archives."""
    human_dir.mkdir(parents=True, exist_ok=True)
    dst_motion = human_dir / "motion.npz"
    if src_motion.resolve() != dst_motion.resolve():
        shutil.copyfile(src_motion, dst_motion)
    artifacts["human_motion_npz"] = dst_motion

    for key, filename in (
        ("human_motion_bvh", "motion_lafan1.bvh"),
        ("vision_preview", "preview_2d3d.jpg"),
    ):
        src_file = entry_dir / filename
        if src_file.is_file():
            dst_file = human_dir / filename
            if src_file.resolve() != dst_file.resolve():
                shutil.copyfile(src_file, dst_file)
            artifacts[key] = dst_file


def _resolve_motion_input(motion_path: str | Path) -> Path:
    src = Path(motion_path)
    if src.is_dir():
        candidate = src / "motion.npz"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Expected motion.npz inside directory: {src}")
    if not src.is_file():
        raise FileNotFoundError(f"Vision motion file not found: {src}")
    return src


def run_pipeline(
    video_path: str | Path | None = None,
    pipeline_config_path: str | Path = DEFAULT_PIPELINE_CONFIG,
    render_video: bool = False,
    *,
    motion_path: str | Path | None = None,
    runs_dir: str | Path | None = None,
    experiment: str | None = None,
    vision_store: str | Path | None = DEFAULT_VISION_STORE,
    refresh_vision: bool = False,
    rl_policy: str | Path | None = None,
    enable_rl_policy: bool = True,
) -> Dict[str, Any]:
    """Run the full pipeline from video or cached motion.npz into a new archive."""
    if (video_path is None) == (motion_path is None):
        raise ValueError("Provide exactly one of video_path or motion_path.")

    config_path = Path(pipeline_config_path)
    config_content = config_path.read_bytes()
    raw_cfg = yaml.safe_load(config_content)["pipeline"]
    experiment_name = experiment if experiment is not None else raw_cfg["name"]
    archive_root = runs_dir if runs_dir is not None else raw_cfg.get("runs_dir", "runs")
    code = code_info()

    if motion_path is not None:
        src_motion = _resolve_motion_input(motion_path)
        meta = read_vision_meta(src_motion.parent)
        backend_name = (
            str(meta["backend"])
            if meta and meta.get("backend")
            else str((load_human_motion(src_motion).metadata or {}).get("backend", "unknown"))
        )
        run_dir = reserve_run(Path(archive_root), experiment_name, src_motion)
        source = source_info(src_motion)
        input_kind = "vision_motion"
        src_video: Path | None = None
    else:
        assert video_path is not None
        src_video = Path(video_path)
        src_motion = None
        backend_name = SAM3DBODY_BACKEND
        run_dir = reserve_run(Path(archive_root), experiment_name, src_video)
        source = source_info(src_video)
        input_kind = "video"

    record = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "experiment": experiment_name,
        "started_at": timestamp(),
        "status": "running",
        "input_kind": input_kind,
        "input": source,
        "code": code,
        "render_video": render_video,
        "config": "config/pipeline.yaml",
        "vision_backend": backend_name,
    }
    save_manifest(run_dir, record)
    try:
        cfgs = snapshot_configs(run_dir, config_content, raw_cfg["configs"])
        store_path = Path(vision_store) if vision_store is not None else None
        rl_policy_path = Path(rl_policy) if rl_policy is not None else None
        if (
            src_motion is None
            and store_path == DEFAULT_VISION_STORE
            and not refresh_vision
            and rl_policy_path is None
            and enable_rl_policy
        ):
            report = _run_stages(src_video, cfgs, run_dir, render_video)
        elif rl_policy_path is None and enable_rl_policy:
            report = _run_stages(
                src_video,
                cfgs,
                run_dir,
                render_video,
                motion_path=src_motion,
                vision_store=store_path,
                refresh_vision=refresh_vision,
            )
        else:
            report = _run_stages(
                src_video,
                cfgs,
                run_dir,
                render_video,
                motion_path=src_motion,
                vision_store=store_path,
                refresh_vision=refresh_vision,
                rl_policy=rl_policy_path,
                enable_rl_policy=enable_rl_policy,
            )
        report.update(run_id=run_dir.name, experiment=experiment_name)
        save_evaluation_report(report, run_dir / "report.json")
    except BaseException as exc:
        record.update(
            status="failed",
            finished_at=timestamp(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        save_manifest(run_dir, record)
        raise

    record.update(status="succeeded", finished_at=timestamp(), report="report.json")
    save_manifest(run_dir, record)
    return {**report, "run_dir": str(run_dir)}


def _run_vision_stage(
    src_video: Path | None,
    motion_path: Path | None,
    cfgs: dict[str, Path],
    human_dir: Path,
    render_video: bool,
    vision_store: Path | None,
    refresh_vision: bool,
    artifacts: dict[str, Path],
):
    """Load cached/direct vision motion or extract from RGB video."""
    vision_cfg = load_vision_config(cfgs["vision"]) if cfgs.get("vision") and cfgs["vision"].is_file() else None
    if motion_path is not None:
        human_motion = load_human_motion(motion_path)
        _materialize_vision_artifacts(motion_path, motion_path.parent, human_dir, artifacts)
        resolved_video = resolve_source_video_for_motion(motion_path, human_motion)
        backend = str((human_motion.metadata or {}).get("backend", "unknown"))
        vision_source = {
            "mode": "motion",
            "backend": backend,
            "entry_dir": str(motion_path.parent),
            "motion_path": str(motion_path),
            "postprocess_version": (human_motion.metadata or {}).get("postprocess_version"),
            "postprocess_current": (
                is_postprocess_current(human_motion, vision_cfg)
                if backend == SAM3DBODY_BACKEND
                else None
            ),
        }
        return human_motion, resolved_video, vision_source

    assert src_video is not None
    cached = None
    if vision_store is not None and not refresh_vision:
        cached = load_cached_vision_motion(
            src_video,
            backend=SAM3DBODY_BACKEND,
            store_root=vision_store,
            require_current_preprocessing=True,
            require_current_postprocess=True,
            vision_config=vision_cfg,
        )
    if cached is not None:
        human_motion, entry_dir = cached
        _materialize_vision_artifacts(entry_dir / "motion.npz", entry_dir, human_dir, artifacts)
        vision_source = {
            "mode": "cache",
            "backend": SAM3DBODY_BACKEND,
            "entry_dir": str(entry_dir),
            "postprocess_version": (human_motion.metadata or {}).get("postprocess_version"),
            "postprocess_current": True,
        }
        return human_motion, src_video, vision_source

    if vision_store is not None and not refresh_vision:
        cached_bvh = load_cached_vision_bvh(
            src_video,
            backend=SAM3DBODY_BACKEND,
            store_root=vision_store,
            require_current_preprocessing=True,
            vision_config=vision_cfg,
        )
        if cached_bvh is not None:
            _, entry_dir = cached_bvh
            human_motion = repostprocess_cached_bvh(
                entry_dir=entry_dir,
                video_path=src_video,
                config_path=cfgs["vision"],
                render_preview=False,
            )
            _materialize_vision_artifacts(entry_dir / "motion.npz", entry_dir, human_dir, artifacts)
            vision_source = {
                "mode": "repostprocess_bvh",
                "backend": SAM3DBODY_BACKEND,
                "entry_dir": str(entry_dir),
                "postprocess_version": (human_motion.metadata or {}).get("postprocess_version"),
                "postprocess_current": True,
            }
            return human_motion, src_video, vision_source

    human_motion = extract_human_motion(
        video_path=src_video,
        config_path=cfgs["vision"],
        output_dir=human_dir,
        export_bvh=True,
        render_preview=True,
        render_video=render_video,
        artifacts=artifacts,
    )
    cache_entry: str | None = None
    if vision_store is not None and src_video.is_file():
        entry_dir = vision_entry_dir(
            src_video, backend=SAM3DBODY_BACKEND, store_root=vision_store
        )
        save_vision_cache_entry(
            entry_dir=entry_dir,
            video_path=src_video,
            motion=human_motion,
            bvh_path=artifacts.get("human_motion_bvh"),
            preview_path=artifacts.get("vision_preview"),
            backend=SAM3DBODY_BACKEND,
        )
        cache_entry = str(entry_dir)
    vision_source = {
        "mode": "extract",
        "backend": SAM3DBODY_BACKEND,
        "entry_dir": cache_entry,
    }
    return human_motion, src_video, vision_source


def _resolve_rl_policy_path(
    enable_rl_policy: bool,
    rl_policy: Path | None,
    ctrl_cfg,
) -> Path | None:
    if not enable_rl_policy:
        return None
    candidate = rl_policy if rl_policy is not None else ctrl_cfg.rl_policy_checkpoint
    if candidate is not None and candidate.is_file():
        return candidate
    if rl_policy is not None or ctrl_cfg.rl_tracker.require_for_pipeline:
        hint = (
            "Configure a valid ONNX checkpoint under control.rl_tracker.policy_checkpoint "
            "or pass --rl-policy <path> (or --allow-kinematic-only for diagnostic kinematic runs)."
        )
        raise FileNotFoundError(
            f"RL policy checkpoint required for physical execution was not found: {candidate}. {hint}"
        )
    return None


def _build_rl_execution_summary(
    *,
    optimized_traj: RobotTrajectoryData,
    rl_sim,
    rl_ctrl: SonicMotionTrackingController,
    rl_actions: list[np.ndarray],
    ctrl_cfg,
    robot_cfg,
    limits,
    policy_dt: float,
    resolved_rl_policy: Path,
    human_rl_fid: dict[str, Any] | None,
    physics_audit: PhysicsLimitAudit | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute RL tracking, smoothness, and quality verdict via unified evaluation metrics."""
    rl_metrics = compute_rl_execution_metrics(
        ref_traj=optimized_traj,
        sim_root_pos=rl_sim.sim_root_pos,
        sim_root_rot_xyzw=rl_sim.sim_root_rot_xyzw,
        sim_dof_pos=rl_sim.sim_dof_pos,
        sim_dof_vel=rl_sim.sim_dof_vel,
        sim_com_pos=rl_sim.sim_com_pos,
        foot_pos_l=rl_sim.foot_pos_l,
        foot_pos_r=rl_sim.foot_pos_r,
        torque_saturation_rate=rl_sim.torque_saturation_rate,
        survived_steps=rl_sim.survived_steps,
        total_steps=rl_sim.total_steps,
        fell_at_step=rl_sim.fell_at_step,
        joint_groups=[str(j.get("group", "")) for j in robot_cfg.joints],
        sim_foot_contact=rl_sim.sim_foot_contact,
        actions=rl_actions,
        physics_audit=physics_audit,
        pos_min=limits.pos_min,
        pos_max=limits.pos_max,
        vel_max=limits.vel_max,
        acc_max=limits.acc_max,
    )
    dof_rmse = rl_metrics["dof_tracking_rmse_rad"]
    upper_rmse = rl_metrics["upper_body_dof_rmse_rad"]
    rms_jerk = rl_metrics["rms_jerk_rad_s3"]
    acc_gt6 = rl_metrics["acc_power_above_6hz_ratio"]
    slip_val = rl_metrics.get("mean_foot_slip_per_step_m")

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
    if rl_sim.worst_self_collision_mm > eq.max_self_collision_mm:
        quality_violations.append("worst_self_collision_mm")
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
        if rl_sim.fell_at_step is not None
        else ("passed" if not quality_violations else "degraded")
    )
    rl_metrics_report: dict[str, Any] = {
        **rl_metrics,
        "worst_self_collision_mm": rl_sim.worst_self_collision_mm,
        "sim_dt_s": ctrl_cfg.sim_dt,
        "control_dt_s": ctrl_cfg.control_dt,
        "policy_dt_s": policy_dt,
        "policy_checkpoint": str(resolved_rl_policy),
        "actor_obs": rl_ctrl.meta.actor_obs,
        "history_length": rl_ctrl.meta.history_length,
        "human_to_rl_execution": human_rl_fid,
    }
    physical_execution: dict[str, Any] = {
        "controller": "rl_tracker",
        "status": exec_status,
        "fell": rl_sim.fell_at_step is not None,
        "fell_at_step": rl_sim.fell_at_step,
        "survived_steps": int(rl_sim.survived_steps),
        "total_steps": int(rl_sim.total_steps),
        "episode_survival_ratio": float(rl_metrics["episode_survival_ratio"]),
        "dof_tracking_rmse_rad": float(dof_rmse) if dof_rmse is not None else None,
        "upper_body_dof_rmse_rad": upper_rmse,
        "root_pos_err_m": root_pos_err,
        "final_root_xy_err_m": final_root_xy_err,
        "root_ori_err_deg": root_ori_err_deg,
        "forearm_err_l_deg": float(forearm_l_deg) if forearm_l_deg is not None else None,
        "forearm_err_r_deg": float(forearm_r_deg) if forearm_r_deg is not None else None,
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
        "worst_self_collision_mm": rl_sim.worst_self_collision_mm,
        "joint_limit_violation_rate": pos_viol,
        "vel_limit_violation_rate": vel_viol,
        "acc_limit_violation_rate": acc_viol,
        "quality_violations": quality_violations,
        "policy_checkpoint": str(resolved_rl_policy),
    }
    return rl_metrics_report, physical_execution


def _run_stages(
    src_video: Path | None,
    cfgs: dict[str, Path],
    run_dir: Path,
    render_video: bool,
    *,
    motion_path: Path | None = None,
    vision_store: Path | None = DEFAULT_VISION_STORE,
    refresh_vision: bool = False,
    rl_policy: Path | None = None,
    enable_rl_policy: bool = True,
) -> Dict[str, Any]:
    t_pipeline_start = time.perf_counter()
    human_dir = run_dir / "vision"
    retarget_dir = run_dir / "retargeting"
    opt_dir = run_dir / "trajectory_opt"
    sim_dir = run_dir / "simulation"
    sim_dir.mkdir()
    artifacts: dict[str, Path] = {}

    # 1. Vision extraction, reusable cache lookup, or direct motion.npz load
    t_vis_start = time.perf_counter()
    human_motion, compare_video_src, vision_source = _run_vision_stage(
        src_video=src_video,
        motion_path=motion_path,
        cfgs=cfgs,
        human_dir=human_dir,
        render_video=render_video,
        vision_store=vision_store,
        refresh_vision=refresh_vision,
        artifacts=artifacts,
    )
    vision_time_s = time.perf_counter() - t_vis_start

    # 2. Human-to-robot retargeting (U2 unified spatio-temporal kinodynamic solver)
    t_ret_start = time.perf_counter()
    retargeted_traj = retarget_human_motion(
        motion=human_motion,
        robot_config_path=cfgs["robot"],
        retarget_config_path=cfgs["retargeting"],
        output_dir=retarget_dir,
        export_csv=True,
        artifacts=artifacts,
    )
    retargeting_time_s = time.perf_counter() - t_ret_start

    # 3. Rhythm-preserving trajectory optimization
    t_opt_start = time.perf_counter()
    optimized_traj = optimize_trajectory(
        traj=retargeted_traj,
        robot_config_path=cfgs["robot"],
        opt_config_path=cfgs["trajectory_opt"],
        output_dir=opt_dir,
        artifacts=artifacts,
    )
    optimization_time_s = time.perf_counter() - t_opt_start

    # 4. Control & MuJoCo simulation (resolve mandatory RL policy first so missing checkpoint fails fast)
    robot_cfg = load_robot_config(cfgs["robot"])
    limits = load_robot_limits(cfgs["robot"])
    ctrl_cfg = load_control_config(cfgs["control"], cfgs["robot"])
    pd_ctrl = JointPDController.from_config(ctrl_cfg)
    if robot_cfg.kinodynamic_geometry is not None:
        foot_bodies = robot_cfg.kinodynamic_geometry.foot_bodies
    elif robot_cfg.pose_landmarks is not None:
        foot_bodies = robot_cfg.pose_landmarks.ankles
    else:
        raise ValueError(f"Robot config {cfgs['robot']} must define morphology.foot_bodies")
    resolved_rl_policy = _resolve_rl_policy_path(enable_rl_policy, rl_policy, ctrl_cfg)

    rl_sim = None
    rl_ctrl: SonicMotionTrackingController | None = None
    rl_exec_traj: RobotTrajectoryData | None = None
    policy_dt = 0.0
    final_motion_npz: Path | None = None
    final_motion_pkl: Path | None = None
    sonic_motion_csv: Path | None = None
    rl_rollout_raw_npz: Path | None = None
    comparison_video_path: Path | None = None
    rl_metrics_report: Dict[str, Any] | None = None
    physical_execution: Dict[str, Any] = {"controller": "none", "status": "skipped"}
    sonic_cfg = ctrl_cfg.rl_tracker.sonic
    passive_pd = (
        sonic_cfg.head_pd_kp,
        sonic_cfg.head_pd_kd,
        sonic_cfg.head_torque_limit_nm,
    )

    # Run headless auxiliary PD baseline (and headless kinematic playback when not rendering)
    # concurrently on background threads while SONIC physics & ILC execute on the main thread.
    def _run_pd_baseline():
        return run_physics_rollout(
            traj=optimized_traj,
            mjcf_xml=ctrl_cfg.mjcf_xml,
            compute_ctrl_fn=pd_ctrl.compute_torques,
            sim_dt=ctrl_cfg.sim_dt,
            control_dt=ctrl_cfg.control_dt,
            fall_min_base_height_m=ctrl_cfg.fall_min_base_height_m,
            fall_max_roll_pitch_rad=ctrl_cfg.fall_max_roll_pitch_rad,
            output_dir=None,
            render_preview=False,
            render_video=False,
            camera_distance=ctrl_cfg.camera_distance,
            foot_bodies=foot_bodies,
            passive_joint_pd=passive_pd,
        )

    with (
        ThreadPoolExecutor(max_workers=2) as aux_pool,
        tempfile.TemporaryDirectory(prefix="vtm_render_") as tmp_render_str,
    ):
        phys_sim_fut = aux_pool.submit(_run_pd_baseline)
        kin_sim_fut = None
        tmp_render_dir = Path(tmp_render_str)
        kin_out_dir = tmp_render_dir if render_video else sim_dir
        if not render_video and resolved_rl_policy is not None:
            kin_sim_fut = aux_pool.submit(
                run_kinematic_playback,
                traj=optimized_traj,
                mjcf_xml=ctrl_cfg.mjcf_xml,
                output_dir=None,
                render_preview=False,
                render_video=False,
                camera_distance=ctrl_cfg.camera_distance,
                hud_label="3. Kinematic Ref",
                foot_bodies=foot_bodies,
                transcode_h264=False,
            )
            kin_sim = None
        else:
            kin_sim = run_kinematic_playback(
                traj=optimized_traj,
                mjcf_xml=ctrl_cfg.mjcf_xml,
                output_dir=kin_out_dir if (render_video or resolved_rl_policy is None) else None,
                render_preview=(resolved_rl_policy is None),
                render_video=render_video,
                camera_distance=ctrl_cfg.camera_distance,
                hud_label="3. Kinematic Ref",
                foot_bodies=foot_bodies,
                transcode_h264=False,
            )
            if resolved_rl_policy is None and render_video and kin_sim.preview_image_path is not None:
                dst_prev = sim_dir / "sim_kinematic_preview.jpg"
                shutil.copyfile(kin_sim.preview_image_path, dst_prev)
                kin_sim.preview_image_path = dst_prev

        rl_actions: list[np.ndarray] = []
        rl_audit = PhysicsLimitAudit(robot_cfg)
        active_sonic_clip = None
        physics_eval_time_s = 0.0
        ilc_time_s = 0.0
        ilc_accepted_iters = 0
        ilc_evals_run = 0
        policy_step_times_ms: list[float] = []

        if resolved_rl_policy is not None:
            rl_ctrl = SonicMotionTrackingController.from_checkpoint(resolved_rl_policy, ctrl_cfg)
            policy_dt = 1.0 / rl_ctrl.control_freq_hz
            rl_out_dir = tmp_render_dir if render_video else sim_dir
            base_clip = build_sonic_motion_clip(
                optimized_traj,
                ctrl_cfg,
                name=run_dir.name,
                add_standing_ramps=False,
            )

            def _exec_sonic_clip(
                clip,
                *,
                with_video: bool,
                with_preview: bool,
                record_timing: bool = False,
                ctrl_instance: SonicMotionTrackingController | None = None,
            ):
                ctrl_use = rl_ctrl if ctrl_instance is None else ctrl_instance
                ctrl_use.reset_clip(clip)
                step_actions: list[np.ndarray] = []
                step_audit = PhysicsLimitAudit(robot_cfg)
                step_ms: list[float] = []

                def _rl_state_ctrl(qpos, qvel, frame_idx, update_policy=True):
                    t_s = time.perf_counter() if (record_timing and update_policy) else 0.0
                    tau, sat = ctrl_use.compute_torques_from_state(
                        qpos, qvel, frame_idx, update_policy=update_policy
                    )
                    if update_policy:
                        if record_timing:
                            step_ms.append((time.perf_counter() - t_s) * 1000.0)
                        step_actions.append(ctrl_use.last_action)
                    return tau, sat

                sim_res = run_physics_rollout(
                    traj=optimized_traj,
                    mjcf_xml=ctrl_cfg.mjcf_xml,
                    state_ctrl_fn=_rl_state_ctrl,
                    sim_dt=ctrl_cfg.sim_dt,
                    control_dt=ctrl_cfg.control_dt,
                    policy_dt=policy_dt,
                    fall_min_base_height_m=ctrl_cfg.fall_min_base_height_m,
                    fall_max_roll_pitch_rad=ctrl_cfg.fall_max_roll_pitch_rad,
                    output_dir=rl_out_dir if (with_video or with_preview) else None,
                    render_preview=with_preview,
                    render_video=with_video,
                    camera_distance=ctrl_cfg.camera_distance,
                    mode="physics_rl",
                    artifact_prefix="sim_physics_rl",
                    hud_label="4. SONIC Physics",
                    init_qvel_from_traj=True,
                    observe_joints=step_audit.observe,
                    foot_bodies=foot_bodies,
                    passive_joint_pd=passive_pd,
                    transcode_h264=False,
                )
                return sim_res, step_actions, step_audit, step_ms

            ilc_cfg = sonic_cfg.ilc
            t_phys_start = time.perf_counter()
            init_with_video = render_video and not ilc_cfg.enabled
            init_with_preview = not render_video
            rl_sim, rl_actions, rl_audit, policy_step_times_ms = _exec_sonic_clip(
                base_clip,
                with_video=init_with_video,
                with_preview=init_with_preview,
                record_timing=True,
            )
            physics_eval_time_s = time.perf_counter() - t_phys_start
            active_sonic_clip = base_clip

            if ilc_cfg.enabled and rl_sim.fell_at_step is None:
                target_xy = optimized_traj.root_pos[:, :2] - optimized_traj.root_pos[0, :2]
                if (
                    ilc_cfg.human_vel_blend > 0.0
                    and human_motion.keypoints_3d is not None
                    and robot_cfg.kinodynamic_geometry is not None
                ):
                    rcfg = load_retargeting_config(cfgs["retargeting"])
                    can_tgt = extract_canonical_targets(
                        human_motion,
                        nominal_leg_length_m=robot_cfg.kinodynamic_geometry.nominal_leg_length_m,
                        cfg=rcfg.unified,
                    )
                    dt_src = 1.0 / max(can_tgt.fps, 1.0)
                    h_xy_src = (
                        np.vstack([np.zeros((1, 2)), np.cumsum(can_tgt.macro_vel_xy * dt_src, axis=0)])
                        if can_tgt.macro_vel_xy.shape[0] > 0
                        else np.zeros((1, 2))
                    )
                    t_src_g = np.linspace(0.0, 1.0, h_xy_src.shape[0])
                    t_out_g = np.linspace(0.0, 1.0, len(target_xy))
                    h_xy_out = np.column_stack([
                        np.interp(t_out_g, t_src_g, h_xy_src[:, 0]),
                        np.interp(t_out_g, t_src_g, h_xy_src[:, 1]),
                    ])
                    b_vel = float(np.clip(ilc_cfg.human_vel_blend, 0.0, 1.0))
                    target_xy = (1.0 - b_vel) * target_xy + b_vel * h_xy_out

                def _ilc_rollout(cand_clip, ctrl_inst=None, with_prev=(not render_video)):
                    c_sim, c_act, c_aud, _ = _exec_sonic_clip(
                        cand_clip,
                        with_video=False,
                        with_preview=with_prev,
                        record_timing=False,
                        ctrl_instance=ctrl_inst,
                    )
                    return (
                        c_sim.sim_root_pos,
                        c_sim.sim_dof_pos,
                        int(c_sim.survived_steps),
                        (c_sim, c_act, c_aud),
                    )

                # Speculative parallel ILC across 2 threads when running single-video on multi-core CPUs
                use_parallel_ilc = (
                    ilc_cfg.max_evals >= 2
                    and (os.cpu_count() or 1) >= 4
                    and os.environ.get("VTM_ORT_THREADS") != "1"
                )
                ilc_batch_fn = None
                ilc_peer_ctrl = None
                if use_parallel_ilc:
                    ilc_peer_ctrl = SonicMotionTrackingController.from_checkpoint(resolved_rl_policy, ctrl_cfg)

                    def _ilc_batch(cand_clips):
                        # Headless rollouts in worker threads (keep EGL preview off threads)
                        ctrls = [rl_ctrl, ilc_peer_ctrl]
                        with ThreadPoolExecutor(max_workers=len(cand_clips)) as ex:
                            futs = [
                                ex.submit(_ilc_rollout, clip_i, ctrls[i % len(ctrls)], False)
                                for i, clip_i in enumerate(cand_clips)
                            ]
                            return [f.result() for f in futs]

                    ilc_batch_fn = _ilc_batch

                ilc_res = refine_sonic_clip_ilc(
                    ref_traj=optimized_traj,
                    base_clip=base_clip,
                    control_config=ctrl_cfg,
                    rollout_fn=_ilc_rollout,
                    batch_rollout_fn=ilc_batch_fn,
                    joint_groups_xml=[str(j.get("group", "")) for j in robot_cfg.joints],
                    initial_rollout=(
                        rl_sim.sim_root_pos,
                        rl_sim.sim_dof_pos,
                        int(rl_sim.survived_steps),
                        (rl_sim, rl_actions, rl_audit),
                    ),
                    target_xy=target_xy,
                    ilc_cfg=ilc_cfg,
                )
                ilc_time_s = ilc_res.ilc_time_s
                ilc_accepted_iters = ilc_res.accepted_iters
                ilc_evals_run = ilc_res.evals_run
                active_sonic_clip = ilc_res.best_clip
                rl_sim, rl_actions, rl_audit = ilc_res.best_payload

                if render_video:
                    rl_sim, rl_actions, rl_audit, _ = _exec_sonic_clip(
                        active_sonic_clip,
                        with_video=True,
                        with_preview=True,
                        record_timing=False,
                    )
                elif rl_sim.preview_image_path is None:
                    # Render single preview thumbnail from final frame via lightweight kinematic playback
                    prev_sim = run_kinematic_playback(
                        traj=RobotTrajectoryData(
                            robot_name=ctrl_cfg.robot,
                            fps=float(rl_sim.fps),
                            root_pos=rl_sim.sim_root_pos[-1:],
                            root_rot=rl_sim.sim_root_rot_xyzw[-1:],
                            dof_pos=rl_sim.sim_dof_pos[-1:],
                            joint_names=list(optimized_traj.joint_names),
                            quat_order="xyzw",
                        ),
                        mjcf_xml=ctrl_cfg.mjcf_xml,
                        output_dir=rl_out_dir,
                        render_preview=True,
                        render_video=False,
                        camera_distance=ctrl_cfg.camera_distance,
                        artifact_prefix="sim_physics_rl",
                        hud_label="4. SONIC Physics",
                        foot_bodies=foot_bodies,
                        transcode_h264=False,
                    )
                    rl_sim.preview_image_path = prev_sim.preview_image_path
            elif ilc_cfg.enabled and rl_sim.preview_image_path is None:
                rl_sim, rl_actions, rl_audit, _ = _exec_sonic_clip(
                    active_sonic_clip,
                    with_video=render_video,
                    with_preview=True,
                    record_timing=False,
                )

            if render_video and rl_sim.preview_image_path is not None:
                dst_prev = sim_dir / "sim_physics_rl_preview.jpg"
                shutil.copyfile(rl_sim.preview_image_path, dst_prev)
                rl_sim.preview_image_path = dst_prev

            rl_exec_traj = RobotTrajectoryData(
                robot_name=ctrl_cfg.robot,
                fps=float(rl_sim.fps),
                root_pos=rl_sim.sim_root_pos,
                root_rot=rl_sim.sim_root_rot_xyzw,
                dof_pos=rl_sim.sim_dof_pos,
                joint_names=list(optimized_traj.joint_names),
                quat_order="xyzw",
                dof_vel=rl_sim.sim_dof_vel,
                foot_contact=rl_sim.sim_foot_contact,
                metadata={
                    "controller": "rl_tracker",
                    "policy_checkpoint": str(resolved_rl_policy),
                    "ilc_accepted_iters": ilc_accepted_iters,
                },
            )

        if render_video and kin_sim is not None and kin_sim.video_path is not None:
            comparison_video_path = render_four_panel_comparison(
                kinematic_video=kin_sim.video_path,
                rl_video=rl_sim.video_path if rl_sim is not None else None,
                source_video=compare_video_src,
                human_motion=human_motion,
                out_path=sim_dir / "comparison.mp4",
            )

        phys_sim = phys_sim_fut.result()
        if kin_sim_fut is not None:
            kin_sim = kin_sim_fut.result()
    assert kin_sim is not None

    # 5. Quantitative evaluation (only evaluate RL fidelity over survived frames)
    rl_survived_full = (
        rl_exec_traj is not None
        and rl_sim is not None
        and rl_sim.survived_steps >= len(rl_exec_traj.dof_pos)
    )
    fidelity_all = compute_motion_fidelity(
        human_motion,
        retargeted_traj,
        optimized_traj,
        cfgs["robot"],
        extra={"rl_executed": rl_exec_traj} if rl_survived_full else None,
    )
    if rl_survived_full:
        human_rl_fid = (
            fidelity_all.pop("rl_executed", None)
            if fidelity_all.get("status") == "measured"
            else None
        )
    elif rl_exec_traj is not None and rl_sim is not None and rl_sim.survived_steps > 0:
        rl_surv_traj = slice_robot_trajectory(rl_exec_traj, 0, int(rl_sim.survived_steps))
        rl_fid_only = compute_motion_fidelity(human_motion, None, rl_surv_traj, cfgs["robot"])
        human_rl_fid = (
            rl_fid_only["optimized"] if rl_fid_only.get("status") == "measured" else None
        )
    else:
        human_rl_fid = None

    if rl_sim is not None and rl_ctrl is not None and resolved_rl_policy is not None and rl_exec_traj is not None:
        rl_metrics_report, physical_execution = _build_rl_execution_summary(
            optimized_traj=optimized_traj,
            rl_sim=rl_sim,
            rl_ctrl=rl_ctrl,
            rl_actions=rl_actions,
            ctrl_cfg=ctrl_cfg,
            robot_cfg=robot_cfg,
            limits=limits,
            policy_dt=policy_dt,
            resolved_rl_policy=resolved_rl_policy,
            human_rl_fid=human_rl_fid,
            physics_audit=rl_audit,
        )
        rl_exec_traj.metadata["physical_execution"] = dict(physical_execution)
        if rl_sim.fell_at_step is None:
            final_motion_npz = save_robot_trajectory(rl_exec_traj, sim_dir / "physical_motion.npz")
            final_motion_pkl = save_trajectory_pkl(rl_exec_traj, sim_dir / "physical_motion.pkl")
            if sonic_cfg.csv_export_enabled:
                if active_sonic_clip is not None:
                    deploy_clip = (
                        add_standing_ramps_to_clip(active_sonic_clip, ctrl_cfg)
                        if sonic_cfg.standing_ramps.enabled
                        else active_sonic_clip
                    )
                else:
                    deploy_clip = build_sonic_motion_clip(
                        optimized_traj,
                        ctrl_cfg,
                        name=run_dir.name,
                        add_standing_ramps=sonic_cfg.standing_ramps.enabled,
                    )
                sonic_motion_csv = save_sonic_csv(
                    deploy_clip,
                    sim_dir / "sonic_motion_50fps.csv",
                    delimiter=sonic_cfg.csv_export_delimiter,
                )
        else:
            # Never export a fallen rollout as physical_motion; keep diagnostic rollout separately.
            rl_rollout_raw_npz = save_robot_trajectory(
                rl_exec_traj, sim_dir / "rl_rollout_failed.npz"
            )

    vision_metrics = compute_vision_metrics(human_motion)
    retarget_metrics = compute_trajectory_metrics(
        retargeted_traj,
        pos_min=limits.pos_min,
        pos_max=limits.pos_max,
        vel_max=limits.vel_max,
        acc_max=limits.acc_max,
    )
    opt_metrics = compute_trajectory_metrics(
        optimized_traj,
        pos_min=limits.pos_min,
        pos_max=limits.pos_max,
        vel_max=limits.vel_max,
        acc_max=limits.acc_max,
    )
    kin_metrics = compute_tracking_and_stability_metrics(
        ref_traj=optimized_traj,
        sim_root_pos=kin_sim.sim_root_pos,
        sim_dof_pos=kin_sim.sim_dof_pos,
        sim_com_pos=kin_sim.sim_com_pos,
        foot_pos_l=kin_sim.foot_pos_l,
        foot_pos_r=kin_sim.foot_pos_r,
        torque_saturation_rate=kin_sim.torque_saturation_rate,
        survived_steps=kin_sim.survived_steps,
        total_steps=kin_sim.total_steps,
    )
    phys_metrics = compute_tracking_and_stability_metrics(
        ref_traj=optimized_traj,
        sim_root_pos=phys_sim.sim_root_pos,
        sim_dof_pos=phys_sim.sim_dof_pos,
        sim_com_pos=phys_sim.sim_com_pos,
        foot_pos_l=phys_sim.foot_pos_l,
        foot_pos_r=phys_sim.foot_pos_r,
        torque_saturation_rate=phys_sim.torque_saturation_rate,
        survived_steps=phys_sim.survived_steps,
        total_steps=phys_sim.total_steps,
        sim_foot_contact=phys_sim.sim_foot_contact,
    )

    sim_preview_path = (
        rl_sim.preview_image_path if rl_sim is not None else kin_sim.preview_image_path
    )
    outputs = {
        "vision_video": None,
        **artifacts,
        "sim_preview": sim_preview_path,
        "comparison_video": comparison_video_path,
        "final_motion_npz": final_motion_npz,
        "final_motion_pkl": final_motion_pkl,
        "sonic_motion_csv": sonic_motion_csv,
        "rl_rollout_raw_npz": rl_rollout_raw_npz,
    }
    missing_outputs = [key for key, path in outputs.items() if path is not None and not path.is_file()]
    if missing_outputs:
        raise RuntimeError(f"Missing stage outputs: {', '.join(missing_outputs)}")
    total_time_s = time.perf_counter() - t_pipeline_start
    motion_duration_s = float(len(optimized_traj.dof_pos)) / max(float(optimized_traj.fps), 1.0)
    src_frames = int(human_motion.keypoints_3d.shape[0]) if human_motion.keypoints_3d is not None else len(optimized_traj.dof_pos)
    performance: Dict[str, Any] = {
        "motion_duration_s": motion_duration_s,
        "vision_time_s": vision_time_s,
        "retargeting_time_s": retargeting_time_s,
        "retargeting_rtf": retargeting_time_s / max(motion_duration_s, 1e-6),
        "retargeting_fps": float(src_frames) / max(retargeting_time_s, 1e-6),
        "optimization_time_s": optimization_time_s,
        "optimization_rtf": optimization_time_s / max(motion_duration_s, 1e-6),
        "physics_eval_time_s": physics_eval_time_s,
        "policy_step_mean_ms": float(np.mean(policy_step_times_ms)) if policy_step_times_ms else None,
        "policy_step_p95_ms": float(np.percentile(policy_step_times_ms, 95.0)) if policy_step_times_ms else None,
        "ilc_time_s": ilc_time_s,
        "ilc_accepted_iters": int(ilc_accepted_iters),
        "ilc_evals_run": int(ilc_evals_run),
        "total_time_s": total_time_s,
        "total_rtf": total_time_s / max(motion_duration_s, 1e-6),
    }

    report: Dict[str, Any] = {
        "video": str(compare_video_src) if compare_video_src is not None else None,
        "vision_source": vision_source,
        "robot": ctrl_cfg.robot,
        "outputs": {
            key: path.relative_to(run_dir).as_posix() if path is not None else None
            for key, path in outputs.items()
        },
        "performance": performance,
        "vision_metrics": vision_metrics,
        "motion_fidelity": fidelity_all,
        "retargeting_metrics": retarget_metrics,
        "optimization_metrics": opt_metrics,
        "optimization_summary": optimized_traj.metadata.get("trajectory_opt", {}),
        "physical_constraints": optimized_traj.metadata.get("physical_constraints", {}),
        "physical_feasibility": optimized_traj.metadata["physical_feasibility"],
        "physical_execution": physical_execution,
        "kinematic_sim_metrics": kin_metrics,
        "physics_pd_sim_metrics": {
            **phys_metrics,
            "fell_at_step": phys_sim.fell_at_step,
            "sim_dt_s": ctrl_cfg.sim_dt,
            "control_dt_s": ctrl_cfg.control_dt,
        },
    }
    if rl_metrics_report is not None:
        report["physics_rl_sim_metrics"] = rl_metrics_report
    return report


def run_pipeline_batch(
    *,
    video_target: str | Path | None = None,
    motion_target: str | Path | None = None,
    vision_backend: str | None = None,
    pipeline_config_path: str | Path = DEFAULT_PIPELINE_CONFIG,
    render_video: bool = False,
    runs_dir: str | Path | None = None,
    experiment: str | None = None,
    vision_store: str | Path | None = DEFAULT_VISION_STORE,
    refresh_vision: bool = False,
    continue_on_error: bool = True,
    rl_policy: str | Path | None = None,
    enable_rl_policy: bool = True,
) -> Dict[str, Any]:
    """Run downstream (or cached full) pipeline over a directory of videos or motion.npz files."""
    if (video_target is None) == (motion_target is None):
        raise ValueError("Provide exactly one of video_target or motion_target.")

    config_path = Path(pipeline_config_path)
    raw_cfg = yaml.safe_load(config_path.read_bytes())["pipeline"]
    experiment_name = experiment if experiment is not None else raw_cfg["name"]
    archive_root = Path(runs_dir if runs_dir is not None else raw_cfg.get("runs_dir", "runs"))

    if motion_target is not None:
        items = discover_vision_motions(motion_target, backend=vision_backend)
        if not items:
            raise ValueError(f"No motion.npz files found under {motion_target}")
        mode = "motion"
    else:
        assert video_target is not None
        items = discover_videos(video_target)
        if not items:
            raise ValueError(f"No videos found under {video_target}")
        mode = "video"

    results: list[dict[str, Any]] = []
    for item in items:
        clip = item.parent.name if item.name == "motion.npz" else item.stem
        try:
            report = run_pipeline(
                video_path=item if mode == "video" else None,
                motion_path=item if mode == "motion" else None,
                pipeline_config_path=config_path,
                render_video=render_video,
                runs_dir=archive_root,
                experiment=experiment_name,
                vision_store=vision_store,
                refresh_vision=refresh_vision,
                rl_policy=rl_policy,
                enable_rl_policy=enable_rl_policy,
            )
            pc = report.get("physical_constraints", {})
            om = report.get("optimization_metrics", {})
            pe = report.get("physical_execution") or {}
            perf = report.get("performance") or {}
            row = {
                "clip": clip,
                "status": "succeeded",
                "run_id": report["run_id"],
                "run_dir": report["run_dir"],
                "vision_source": report.get("vision_source"),
                "physical_feasibility": report.get("physical_feasibility"),
                "physical_execution": pe,
                "performance": perf,
                "grounded_foot_float_median_mm": pc.get("grounded_foot_float_median_mm"),
                "ground_penetration_frame_rate": pc.get("ground_penetration_frame_rate"),
                "self_collision_frame_rate": pc.get("self_collision_frame_rate"),
                "acc_limit_violation_rate": pc.get("acc_limit_violation_rate"),
                "rms_jerk_rad_s3": om.get("rms_jerk_rad_s3"),
            }
            if pe.get("controller") == "rl_tracker":
                row["rl_episode_survival_ratio"] = pe.get("episode_survival_ratio")
                row["rl_joint_tracking_rmse_rad"] = pe.get("dof_tracking_rmse_rad")
            results.append(row)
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
        "experiment": experiment_name,
        "mode": mode,
        "vision_backend_filter": vision_backend,
        "total": len(results),
        "succeeded": sum(1 for r in results if r["status"] == "succeeded"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "created_at": timestamp(),
        "runs": results,
    }
    exp_dir = archive_root / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary_path = exp_dir / f"batch-{ts}.json"
    suffix = 2
    while summary_path.exists():
        summary_path = exp_dir / f"batch-{ts}-{suffix}.json"
        suffix += 1
    tmp_path = summary_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(summary_path)
    return {**summary, "summary_path": str(summary_path)}
