"""CLI entry point for MuJoCo video rendering and interactive 3D playback."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
from typing import Optional

import numpy as np
import yaml

from video_to_movement.common.schemas import HumanMotionData, RobotTrajectoryData

from .mujoco_sim import (
    launch_interactive_viewer,
    render_side_by_side_comparison,
    render_three_panel_comparison,
    run_kinematic_playback,
)

DEFAULT_ROBOT_CONFIG = Path("config/robots/roban_s17/robot_roban_s17.yaml")


def _load_trajectory_pkl(path: Path) -> RobotTrajectoryData:
    if not path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {path}")
    with path.open("rb") as f:
        d = pickle.load(f)
    return RobotTrajectoryData(
        robot_name=str(d.get("robot", "roban_s17")),
        fps=float(d["fps"]),
        root_pos=np.asarray(d["root_pos"], dtype=np.float64),
        root_rot=np.asarray(d["root_rot"], dtype=np.float64),
        dof_pos=np.asarray(d["dof_pos"], dtype=np.float64),
        joint_names=list(d.get("joint_names", [])),
        quat_order=str(d.get("quat_order", "xyzw")),
        dof_vel=np.asarray(d["dof_vel"], dtype=np.float64) if d.get("dof_vel") is not None else None,
        dof_acc=np.asarray(d["dof_acc"], dtype=np.float64) if d.get("dof_acc") is not None else None,
        foot_contact=np.asarray(d["foot_contact"], dtype=np.float32) if d.get("foot_contact") is not None else None,
        com_pos=np.asarray(d["com_pos"], dtype=np.float64) if d.get("com_pos") is not None else None,
        metadata=dict(d.get("metadata", {})),
    )


def _load_human_motion_npz(path: Path) -> HumanMotionData:
    if not path.is_file():
        raise FileNotFoundError(f"HumanMotionData file not found: {path}")
    with np.load(path, allow_pickle=False) as d:
        return HumanMotionData(
            fps=float(d["fps"].item()),
            model_type=str(d["model_type"].item()),
            root_transl=np.array(d["root_transl"], dtype=np.float32),
            global_orient=np.array(d["global_orient"], dtype=np.float32),
            body_pose=np.array(d["body_pose"], dtype=np.float32),
            betas=np.array(d["betas"], dtype=np.float32),
            foot_contact=np.array(d["foot_contact"], dtype=np.float32) if "foot_contact" in d else None,
            keypoints_3d=np.array(d["keypoints_3d"], dtype=np.float32) if "keypoints_3d" in d else None,
        )


def _resolve_mjcf(robot_config: Path, mjcf_override: Optional[str]) -> Path:
    if mjcf_override:
        return Path(mjcf_override)
    raw = yaml.safe_load(robot_config.read_text(encoding="utf-8")) or {}
    mjcf = raw.get("robot", {}).get("mjcf_xml")
    if not mjcf:
        raise ValueError(f"robot.mjcf_xml missing in {robot_config}")
    return Path(mjcf)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render MuJoCo playback MP4 / side-by-side comparison or open interactive 3D viewer."
    )
    parser.add_argument("--traj", required=True, help="Robot trajectory .pkl (optimized.pkl or retargeted.pkl).")
    parser.add_argument("--robot-config", default=str(DEFAULT_ROBOT_CONFIG), help="Robot YAML with mjcf_xml.")
    parser.add_argument("--mjcf", default=None, help="Optional override MJCF XML path.")
    parser.add_argument("--out", "--output-dir", help="Output directory for rendered videos.")
    parser.add_argument("--source-video", default=None, help="Optional raw RGB video for comparison MP4.")
    parser.add_argument("--human-motion", default=None, help="Optional motion.npz for 3-panel comparison MP4.")
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo 3D viewer.")
    parser.add_argument("--speed", type=float, default=1.0, help="Interactive viewer playback speed.")
    parser.add_argument("--no-loop", action="store_true", help="Play once in interactive viewer.")
    args = parser.parse_args()
    if not args.viewer and not args.out:
        parser.error("--out is required when rendering video")

    traj = _load_trajectory_pkl(Path(args.traj))
    mjcf = _resolve_mjcf(Path(args.robot_config), args.mjcf)

    if args.out:
        out_dir = Path(args.out)
        res = run_kinematic_playback(
            traj=traj,
            mjcf_xml=mjcf,
            output_dir=out_dir,
            render_preview=True,
            render_video=True,
        )
        print(f"Saved MuJoCo kinematic video: {res.video_path}")
        if args.source_video and res.video_path is not None:
            if args.human_motion:
                cmp_path = render_three_panel_comparison(
                    source_video=args.source_video,
                    human_motion=_load_human_motion_npz(Path(args.human_motion)),
                    sim_video=res.video_path,
                    out_path=out_dir / "compare_kinematic.mp4",
                )
                print(f"Saved 3-panel comparison video: {cmp_path}")
            else:
                cmp_path = render_side_by_side_comparison(
                    source_video=args.source_video,
                    sim_video=res.video_path,
                    out_path=out_dir / "compare_kinematic.mp4",
                )
                print(f"Saved side-by-side video: {cmp_path}")

    if args.viewer:
        launch_interactive_viewer(
            traj=traj,
            mjcf_xml=mjcf,
            loop=not args.no_loop,
            playback_speed=args.speed,
        )


if __name__ == "__main__":
    main()
