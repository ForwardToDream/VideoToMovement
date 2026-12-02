"""End-to-end orchestrator: RGB Dance Video -> Vision -> Retargeting -> Trajectory Opt -> Control/Sim -> Evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from video_to_movement.control import JointPDController, load_control_config
from video_to_movement.evaluation import (
    compute_tracking_and_stability_metrics,
    compute_trajectory_metrics,
    save_evaluation_report,
)
from video_to_movement.retargeting import retarget_human_motion
from video_to_movement.simulation import (
    render_three_panel_comparison,
    run_kinematic_playback,
    run_physics_rollout,
)
from video_to_movement.trajectory_opt import load_robot_limits, optimize_trajectory
from video_to_movement.vision import extract_human_motion

DEFAULT_PIPELINE_CONFIG = Path("config/robots/roban_s17/pipeline_roban_s17_inplace.yaml")


def run_pipeline(
    video_path: str | Path,
    pipeline_config_path: str | Path = DEFAULT_PIPELINE_CONFIG,
    render_video: bool = False,
) -> Dict[str, Any]:
    """Run the full video-to-humanoid-dance pipeline and return structured metrics."""
    src_video = Path(video_path)
    stem = src_video.stem
    raw_cfg = (yaml.safe_load(Path(pipeline_config_path).read_text(encoding="utf-8")) or {}).get(
        "pipeline", {}
    )
    cfgs = raw_cfg["configs"]
    paths = raw_cfg["paths"]

    human_dir = Path(paths["human_motion_dir"]) / stem
    retarget_dir = Path(paths["retargeted_motion_dir"]) / stem
    opt_dir = Path(paths["optimized_motion_dir"]) / stem
    exp_dir = Path(paths["experiments_dir"]) / stem
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Vision extraction
    human_motion = extract_human_motion(
        video_path=src_video,
        config_path=cfgs["vision"],
        output_dir=human_dir,
        export_bvh=True,
        render_preview=True,
        render_video=render_video,
    )

    # 2. Human-to-robot retargeting
    retargeted_traj = retarget_human_motion(
        motion=human_motion,
        robot_config_path=cfgs["robot"],
        retarget_config_path=cfgs["retargeting"],
        output_dir=retarget_dir,
        export_csv=True,
    )

    # 3. Rhythm-preserving trajectory optimization
    optimized_traj = optimize_trajectory(
        traj=retargeted_traj,
        robot_config_path=cfgs["robot"],
        opt_config_path=cfgs["trajectory_opt"],
        output_dir=opt_dir,
    )

    # 4. Control & MuJoCo simulation (kinematic + 500Hz physics PD rollout)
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
        output_dir=exp_dir,
        render_preview=True,
        render_video=render_video,
        camera_distance=ctrl_cfg.camera_distance,
    )
    phys_sim = run_physics_rollout(
        traj=optimized_traj,
        mjcf_xml=ctrl_cfg.mjcf_xml,
        compute_ctrl_fn=pd_ctrl.compute_torques,
        sim_dt=ctrl_cfg.sim_dt,
        fall_min_base_height_m=ctrl_cfg.fall_min_base_height_m,
        fall_max_roll_pitch_rad=ctrl_cfg.fall_max_roll_pitch_rad,
        output_dir=exp_dir,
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
            out_path=exp_dir / "compare_kinematic.mp4",
        )

    # 5. Quantitative evaluation
    retarget_metrics = compute_trajectory_metrics(
        retargeted_traj, pos_min=limits.pos_min, pos_max=limits.pos_max, vel_max=limits.vel_max
    )
    opt_metrics = compute_trajectory_metrics(
        optimized_traj, pos_min=limits.pos_min, pos_max=limits.pos_max, vel_max=limits.vel_max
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

    report: Dict[str, Any] = {
        "video": str(src_video),
        "robot": ctrl_cfg.robot,
        "outputs": {
            "human_motion_npz": str(human_dir / "motion.npz"),
            "human_motion_bvh": str(human_dir / "motion_lafan1.bvh"),
            "vision_preview": str(human_dir / "preview_2d3d.jpg"),
            "retargeted_pkl": str(retarget_dir / "retargeted.pkl"),
            "optimized_pkl": str(opt_dir / "optimized.pkl"),
            "sim_kinematic_preview": str(kin_sim.preview_image_path) if kin_sim.preview_image_path else None,
            "sim_physics_preview": str(phys_sim.preview_image_path) if phys_sim.preview_image_path else None,
            "sim_kinematic_video": str(kin_sim.video_path) if kin_sim.video_path else None,
            "sim_physics_video": str(phys_sim.video_path) if phys_sim.video_path else None,
            "compare_kinematic_video": str(compare_video_path) if compare_video_path else None,
        },
        "retargeting_metrics": retarget_metrics,
        "optimization_metrics": opt_metrics,
        "optimization_summary": optimized_traj.metadata.get("trajectory_opt", {}),
        "kinematic_sim_metrics": kin_metrics,
        "physics_pd_sim_metrics": {
            **phys_metrics,
            "fell_at_step": phys_sim.fell_at_step,
        },
    }
    save_evaluation_report(report, exp_dir / "report.json")
    return report
