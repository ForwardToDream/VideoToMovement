"""CLI entry point for MuJoCo video rendering and interactive 3D playback."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import yaml

from video_to_movement.common import load_human_motion, load_trajectory_pkl

from .mujoco_sim import (
    launch_interactive_viewer,
    render_side_by_side_comparison,
    render_three_panel_comparison,
    run_kinematic_playback,
)

DEFAULT_ROBOT_CONFIG = Path("config/robots/roban_s17/robot_roban_s17.yaml")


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

    traj = load_trajectory_pkl(Path(args.traj))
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
                    human_motion=load_human_motion(Path(args.human_motion)),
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
