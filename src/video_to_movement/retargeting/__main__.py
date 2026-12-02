"""CLI entry point for retargeting HumanMotionData (.npz) to RobotTrajectoryData."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from video_to_movement.common.schemas import HumanMotionData

from .runner import DEFAULT_RETARGET_CONFIG, DEFAULT_ROBOT_CONFIG, retarget_human_motion


def _load_human_npz(path: Path) -> HumanMotionData:
    with np.load(path, allow_pickle=False) as d:
        return HumanMotionData(
            fps=float(d["fps"].item()),
            model_type=str(d["model_type"].item()),
            root_transl=np.array(d["root_transl"], dtype=np.float32),
            global_orient=np.array(d["global_orient"], dtype=np.float32),
            body_pose=np.array(d["body_pose"], dtype=np.float32),
            betas=np.array(d["betas"], dtype=np.float32) if "betas" in d else None,
            foot_contact=np.array(d["foot_contact"], dtype=np.float32) if "foot_contact" in d else None,
            keypoints_3d=np.array(d["keypoints_3d"], dtype=np.float32) if "keypoints_3d" in d else None,
            metadata=json.loads(str(d["metadata_json"].item())) if "metadata_json" in d else {},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Retarget HumanMotionData .npz onto Roban S17.")
    parser.add_argument("--input", required=True, help="Path to vision motion.npz")
    parser.add_argument("--robot-config", default=str(DEFAULT_ROBOT_CONFIG))
    parser.add_argument("--retarget-config", default=str(DEFAULT_RETARGET_CONFIG))
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output_dir) if args.output_dir else Path("data/retargeted_motion") / in_path.parent.name
    motion = _load_human_npz(in_path)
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
