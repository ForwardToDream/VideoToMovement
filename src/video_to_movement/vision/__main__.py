"""CLI entry point for video-to-human-motion extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runner import DEFAULT_CONFIG_PATH, extract_human_motion, extract_vision_batch
from .store import DEFAULT_RAW_VIDEOS_DIR, DEFAULT_VISION_STORE


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract standardized 3D HumanMotionData from a monocular dance video or directory."
    )
    parser.add_argument("--video", required=True, help="Input RGB video path or directory of videos.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to vision.yaml config.",
    )
    parser.add_argument(
        "--output-dir",
        help="Explicit output dir (single-video legacy mode). If omitted, saves into --store-dir.",
    )
    parser.add_argument(
        "--store-dir",
        default=str(DEFAULT_VISION_STORE),
        help="Reusable vision cache root (default: data/vision_motions).",
    )
    parser.add_argument(
        "--raw-videos-dir",
        default=str(DEFAULT_RAW_VIDEOS_DIR),
        help="Base raw videos dir mirrored in --store-dir (default: data/raw_videos).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract even if a valid SHA-256 cached result exists in --store-dir.",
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

    video_target = Path(args.video)
    cfg_path = Path(args.config) if args.config else None

    if args.output_dir is not None:
        if video_target.is_dir():
            parser.error("--output-dir cannot be combined with a directory --video; omit --output-dir to populate --store-dir.")
        motion = extract_human_motion(
            video_path=video_target,
            config_path=cfg_path,
            output_dir=Path(args.output_dir),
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
        return

    results = extract_vision_batch(
        video_target=video_target,
        config_path=cfg_path,
        store_root=Path(args.store_dir),
        raw_videos_root=Path(args.raw_videos_dir),
        force=args.force,
        export_bvh=not args.no_bvh,
        render_preview=not args.no_preview,
        render_video=args.render_video,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
