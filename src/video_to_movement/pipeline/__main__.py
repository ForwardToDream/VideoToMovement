"""CLI entry point for single or batch video-to-humanoid-dance pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_to_movement.vision import DEFAULT_VISION_STORE

from .runner import DEFAULT_PIPELINE_CONFIG, run_pipeline, run_pipeline_batch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end RGB dance video / cached vision motion -> Roban S17 trajectory & MuJoCo verification."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Input dance video (.mp4) or directory of videos.")
    src.add_argument(
        "--motion",
        help="Cached motion.npz file, entry directory, backend directory, or vision_motions root.",
    )
    parser.add_argument(
        "--vision-backend",
        help="Optional backend filter (e.g. sam3dbody, gvhmr, mhr3d) when --motion is a root directory.",
    )
    parser.add_argument(
        "--vision-store",
        default=str(DEFAULT_VISION_STORE),
        help="Reusable vision cache root (default: data/vision_motions).",
    )
    parser.add_argument(
        "--no-vision-cache",
        action="store_true",
        help="Disable automatic vision cache lookup/write-back in --video mode.",
    )
    parser.add_argument(
        "--refresh-vision",
        action="store_true",
        help="Force fresh vision inference even if valid cache exists, and update the cache.",
    )
    parser.add_argument("--config", default=str(DEFAULT_PIPELINE_CONFIG), help="Pipeline YAML.")
    parser.add_argument("--runs-dir", help="Root directory for run archives (default: runs).")
    parser.add_argument("--experiment", help="Archive group (defaults to the pipeline name).")
    parser.add_argument("--render-video", action="store_true", help="Also export MP4 renders.")
    parser.add_argument(
        "--rl-policy",
        help="Universal ONNX RL tracking policy (defaults to control.rl_tracker.policy_checkpoint).",
    )
    parser.add_argument(
        "--allow-kinematic-only",
        "--no-rl-policy",
        dest="allow_kinematic_only",
        action="store_true",
        help="Bypass mandatory RL physical execution (diagnostic or initial RL bootstrap batch only).",
    )
    args = parser.parse_args()

    store = None if args.no_vision_cache else args.vision_store
    rl_kwargs = {
        "rl_policy": args.rl_policy,
        "enable_rl_policy": not args.allow_kinematic_only,
    }

    if args.motion is not None:
        m_path = Path(args.motion)
        is_single_entry = m_path.is_file() or (m_path.is_dir() and (m_path / "motion.npz").is_file())
        if is_single_entry:
            result = run_pipeline(
                motion_path=m_path,
                pipeline_config_path=args.config,
                render_video=args.render_video,
                runs_dir=args.runs_dir,
                experiment=args.experiment,
                vision_store=store,
                **rl_kwargs,
            )
        else:
            result = run_pipeline_batch(
                motion_target=m_path,
                vision_backend=args.vision_backend,
                pipeline_config_path=args.config,
                render_video=args.render_video,
                runs_dir=args.runs_dir,
                experiment=args.experiment,
                vision_store=store,
                **rl_kwargs,
            )
    else:
        v_path = Path(args.video)
        if v_path.is_dir():
            result = run_pipeline_batch(
                video_target=v_path,
                pipeline_config_path=args.config,
                render_video=args.render_video,
                runs_dir=args.runs_dir,
                experiment=args.experiment,
                vision_store=store,
                refresh_vision=args.refresh_vision,
                **rl_kwargs,
            )
        else:
            result = run_pipeline(
                video_path=v_path,
                pipeline_config_path=args.config,
                render_video=args.render_video,
                runs_dir=args.runs_dir,
                experiment=args.experiment,
                vision_store=store,
                refresh_vision=args.refresh_vision,
                **rl_kwargs,
            )

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
