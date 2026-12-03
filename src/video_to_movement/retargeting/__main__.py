"""CLI entry point for retargeting HumanMotionData (.npz) to RobotTrajectoryData."""

from __future__ import annotations

import argparse
from pathlib import Path

from video_to_movement.common import load_human_motion

from .runner import DEFAULT_RETARGET_CONFIG, DEFAULT_ROBOT_CONFIG, retarget_human_motion


def main() -> None:
    parser = argparse.ArgumentParser(description="Retarget HumanMotionData .npz onto Roban S17.")
    parser.add_argument("--input", required=True, help="Path to vision motion.npz")
    parser.add_argument("--robot-config", default=str(DEFAULT_ROBOT_CONFIG))
    parser.add_argument("--retarget-config", default=str(DEFAULT_RETARGET_CONFIG))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    motion = load_human_motion(in_path)
    traj = retarget_human_motion(
        motion,
        robot_config_path=args.robot_config,
        retarget_config_path=args.retarget_config,
        output_dir=out_dir,
    )
    print(
        f"[OK] Retargeted {traj.dof_pos.shape[0]} frames ({traj.dof_pos.shape[1]} DoFs) "
        f"@ {traj.fps:.1f} fps -> {out_dir}"
    )


if __name__ == "__main__":
    main()
