"""End-to-end orchestrator: RGB Dance Video -> Vision -> Retargeting -> Trajectory Opt -> Control/Sim -> Evaluation."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
from typing import Any, Dict

import yaml

from video_to_movement.control import JointPDController, load_control_config
from video_to_movement.evaluation import (
    compute_tracking_and_stability_metrics,
    compute_trajectory_metrics,
    compute_vision_metrics,
    save_evaluation_report,
)
from video_to_movement.retargeting import retarget_human_motion
from video_to_movement.simulation import (
    render_three_panel_comparison,
    run_kinematic_playback,
    run_physics_rollout,
)
from video_to_movement.trajectory_opt import load_robot_limits, optimize_trajectory
from video_to_movement.vision import SAM3DBODY_BACKEND, extract_human_motion

from .run_storage import (
    code_info,
    reserve_run,
    save_manifest,
    snapshot_configs,
    source_info,
    timestamp,
)

DEFAULT_PIPELINE_CONFIG = Path("experiments/roban_s17_inplace_dance/pipeline.yaml")


def run_pipeline(
    video_path: str | Path,
    pipeline_config_path: str | Path = DEFAULT_PIPELINE_CONFIG,
    render_video: bool = False,
    *,
    runs_dir: str | Path | None = None,
    experiment: str | None = None,
) -> Dict[str, Any]:
    """Run the full pipeline into a new archive and return its report."""
    src_video = Path(video_path)
    config_path = Path(pipeline_config_path)
    config_content = config_path.read_bytes()
    raw_cfg = yaml.safe_load(config_content)["pipeline"]
    experiment_name = experiment if experiment is not None else raw_cfg["name"]
    archive_root = runs_dir if runs_dir is not None else raw_cfg.get("runs_dir", "runs")
    source = source_info(src_video)
    code = code_info()
    run_dir = reserve_run(Path(archive_root), experiment_name, src_video)
    record = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "experiment": experiment_name,
        "started_at": timestamp(),
        "status": "running",
        "input": source,
        "code": code,
        "render_video": render_video,
        "config": "config/pipeline.yaml",
        "vision_backend": SAM3DBODY_BACKEND,
    }
    save_manifest(run_dir, record)
    try:
        cfgs = snapshot_configs(run_dir, config_content, raw_cfg["configs"])
        report = _run_stages(src_video, cfgs, run_dir, render_video)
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


def _run_stages(
    src_video: Path, cfgs: dict[str, Path], run_dir: Path, render_video: bool
) -> Dict[str, Any]:
    human_dir = run_dir / "vision"
    retarget_dir = run_dir / "retargeting"
    opt_dir = run_dir / "trajectory_opt"
    sim_dir = run_dir / "simulation"
    sim_dir.mkdir()
    artifacts: dict[str, Path] = {}

    # 1. Vision extraction
    human_motion = extract_human_motion(
        video_path=src_video,
        config_path=cfgs["vision"],
        output_dir=human_dir,
        export_bvh=True,
        render_preview=True,
        render_video=render_video,
        artifacts=artifacts,
    )

    # 2. Human-to-robot retargeting
    retargeted_traj = retarget_human_motion(
        motion=human_motion,
        robot_config_path=cfgs["robot"],
        retarget_config_path=cfgs["retargeting"],
        output_dir=retarget_dir,
        export_csv=True,
        artifacts=artifacts,
    )

    # 3. Rhythm-preserving trajectory optimization
    optimized_traj = optimize_trajectory(
        traj=retargeted_traj,
        robot_config_path=cfgs["robot"],
        opt_config_path=cfgs["trajectory_opt"],
        output_dir=opt_dir,
        artifacts=artifacts,
    )

    # 4. Control & MuJoCo simulation (kinematic playback and physics PD rollout)
    limits = load_robot_limits(cfgs["robot"])
    ctrl_cfg = load_control_config(cfgs["control"], cfgs["robot"])
    pd_ctrl = JointPDController(
        kp_xml=ctrl_cfg.kp_xml,
        kd_xml=ctrl_cfg.kd_xml,
        torque_limits_xml=ctrl_cfg.torque_limits_xml,
        xml_to_actuator_indices=ctrl_cfg.xml_to_actuator_indices,
        pos_min_xml=ctrl_cfg.pos_min_xml,
        pos_max_xml=ctrl_cfg.pos_max_xml,
        soft_limit_margin_rad=ctrl_cfg.soft_limit_margin_rad,
        enable_torque_clip=ctrl_cfg.enable_torque_clip,
        enable_joint_soft_limit=ctrl_cfg.enable_joint_soft_limit,
    )

    kin_sim = run_kinematic_playback(
        traj=optimized_traj,
        mjcf_xml=ctrl_cfg.mjcf_xml,
        output_dir=sim_dir,
        render_preview=True,
        render_video=render_video,
        camera_distance=ctrl_cfg.camera_distance,
    )
    phys_sim = run_physics_rollout(
        traj=optimized_traj,
        mjcf_xml=ctrl_cfg.mjcf_xml,
        compute_ctrl_fn=pd_ctrl.compute_torques,
        sim_dt=ctrl_cfg.sim_dt,
        control_dt=ctrl_cfg.control_dt,
        fall_min_base_height_m=ctrl_cfg.fall_min_base_height_m,
        fall_max_roll_pitch_rad=ctrl_cfg.fall_max_roll_pitch_rad,
        output_dir=sim_dir,
        render_preview=True,
        render_video=render_video,
        camera_distance=ctrl_cfg.camera_distance,
    )
    compare_video_path = None
    if render_video and kin_sim.video_path is not None and src_video.is_file():
        compare_video_path = render_three_panel_comparison(
            source_video=src_video,
            human_motion=human_motion,
            sim_video=kin_sim.video_path,
            out_path=sim_dir / "compare_kinematic.mp4",
        )

    # 5. Quantitative evaluation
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
    )

    outputs = {
        "vision_video": None,
        **artifacts,
        "sim_kinematic_preview": kin_sim.preview_image_path,
        "sim_physics_preview": phys_sim.preview_image_path,
        "sim_kinematic_video": kin_sim.video_path,
        "sim_physics_video": phys_sim.video_path,
        "compare_kinematic_video": compare_video_path,
    }
    missing_outputs = [key for key, path in outputs.items() if path is not None and not path.is_file()]
    if missing_outputs:
        raise RuntimeError(f"Missing stage outputs: {', '.join(missing_outputs)}")
    return {
        "video": str(src_video),
        "robot": ctrl_cfg.robot,
        "outputs": {
            key: path.relative_to(run_dir).as_posix() if path is not None else None
            for key, path in outputs.items()
        },
        "vision_metrics": vision_metrics,
        "retargeting_metrics": retarget_metrics,
        "optimization_metrics": opt_metrics,
        "optimization_summary": optimized_traj.metadata.get("trajectory_opt", {}),
        "physical_constraints": optimized_traj.metadata.get("physical_constraints", {}),
        "physical_feasibility": optimized_traj.metadata["physical_feasibility"],
        "kinematic_sim_metrics": kin_metrics,
        "physics_pd_sim_metrics": {
            **phys_metrics,
            "fell_at_step": phys_sim.fell_at_step,
            "sim_dt_s": ctrl_cfg.sim_dt,
            "control_dt_s": ctrl_cfg.control_dt,
        },
    }
