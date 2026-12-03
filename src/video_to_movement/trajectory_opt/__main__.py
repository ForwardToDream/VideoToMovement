"""CLI entry point for optimizing a retargeted robot trajectory .pkl."""

from __future__ import annotations

import argparse
from pathlib import Path

from .runner import (
    DEFAULT_OPT_CONFIG,
    DEFAULT_ROBOT_CONFIG,
    load_trajectory_pkl,
    optimize_trajectory,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize retargeted Roban S17 trajectory.")
    parser.add_argument("--input", required=True, help="Path to retargeted.pkl")
    parser.add_argument("--robot-config", default=str(DEFAULT_ROBOT_CONFIG))
    parser.add_argument("--opt-config", default=str(DEFAULT_OPT_CONFIG))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    traj = load_trajectory_pkl(in_path)
    opt = optimize_trajectory(
        traj,
        robot_config_path=args.robot_config,
        opt_config_path=args.opt_config,
        output_dir=out_dir,
    )
    stats = opt.metadata["trajectory_opt"]
    print(
        f"[OK] Optimized {opt.dof_pos.shape[0]} frames @ {opt.fps:.1f} fps | "
        f"jerk reduction = {stats['jerk_reduction_ratio']:.1f}x | pose_rmse = {stats['pose_rmse_rad']:.4f} rad"
    )
    feasibility = opt.metadata["physical_feasibility"]
    print(f"Physical feasibility: {feasibility['status']}")
    for key in ("violations", "unchecked"):
        if feasibility[key]:
            print(f"  {key}: {', '.join(feasibility[key])}")


if __name__ == "__main__":
    main()
