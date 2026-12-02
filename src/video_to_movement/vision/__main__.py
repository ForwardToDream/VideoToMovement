"""CLI entry point for video-to-human-motion extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

from .runner import DEFAULT_CONFIG_PATH, extract_human_motion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract standardized 3D HumanMotionData from a monocular dance video."
    )
    parser.add_argument("--video", required=True, help="Input RGB video path.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to vision.yaml config.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (defaults to data/human_motion/<video_stem>).",
    )
    parser.add_argument(
        "--no-bvh",
        action="store_true",
        help="Skip exporting LAFAN1 BVH.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip rendering preview_2d3d.jpg.",
    )
    parser.add_argument(
        "--render-video",
        action="store_true",
        help="Also render full preview_2d3d.mp4 diagnostic video.",
    )
    args = parser.parse_args()

    motion = extract_human_motion(
        video_path=Path(args.video),
        config_path=Path(args.config) if args.config else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        export_bvh=not args.no_bvh,
        render_preview=not args.no_preview,
        render_video=args.render_video,
    )
    t_len = motion.root_transl.shape[0]
    lc = float(motion.foot_contact[:, 0].mean()) if motion.foot_contact is not None else 0.0
    rc = float(motion.foot_contact[:, 1].mean()) if motion.foot_contact is not None else 0.0
    print(
        f"[OK] Extracted {t_len} frames @ {motion.fps:.1f} fps | "
        f"L/R contact ratio = {lc:.2%}/{rc:.2%}"
    )


if __name__ == "__main__":
    main()
