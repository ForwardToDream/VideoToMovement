"""CLI entry point for full video-to-humanoid-dance pipeline."""

from __future__ import annotations

import argparse
import json

from .runner import DEFAULT_PIPELINE_CONFIG, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end RGB dance video -> Roban S17 trajectory & MuJoCo verification."
    )
    parser.add_argument("--video", required=True, help="Input dance video (.mp4).")
    parser.add_argument("--config", default=str(DEFAULT_PIPELINE_CONFIG), help="Pipeline YAML.")
    parser.add_argument("--runs-dir", help="Root directory for run archives (default: runs).")
    parser.add_argument("--experiment", help="Archive group (defaults to the pipeline name).")
    parser.add_argument("--vision-backend", choices=("sam3dbody", "rtmw3d"))
    parser.add_argument("--render-video", action="store_true", help="Also export MP4 renders.")
    args = parser.parse_args()

    report = run_pipeline(
        video_path=args.video,
        pipeline_config_path=args.config,
        render_video=args.render_video,
        runs_dir=args.runs_dir,
        experiment=args.experiment,
        vision_backend=args.vision_backend,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
