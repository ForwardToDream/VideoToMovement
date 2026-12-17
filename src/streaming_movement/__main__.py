"""CLI entry point for causal streaming imitation (simulated camera archive & live webcam GUI).

Simulated camera stream -> exact offline-identical outputs (`runs/<experiment>/<run_id>/`):
    MUJOCO_GL=egl .venv/bin/python -m streaming_movement \
      --video path/to/video.mp4 --filter balanced --render-video

    MUJOCO_GL=egl .venv/bin/python -m streaming_movement \
      --motion data/vision_motions/sam3dbody/target/dltv/motion.npz

Interactive live webcam window:
    MUJOCO_GL=egl .venv/bin/python -m streaming_movement --camera 0 --filter balanced
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from .camera_stream import SimulatedCameraConfig
from .live_demo import run_live_demo
from .pipeline import (
    DEFAULT_STREAMING_PIPELINE_CONFIG,
    StreamingPipelineConfig,
    _resolve_configs,
    run_streaming_batch,
    run_streaming_pipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Causal streaming human-to-humanoid imitation (simulated camera archive or live webcam)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="Video file or directory fed as a simulated RGB camera stream.")
    src.add_argument("--motion", type=Path, help="Cached motion.npz file or directory fed as a simulated 3D stream.")
    src.add_argument("--camera", type=int, help="Live webcam device index (launches interactive GUI window).")

    parser.add_argument("--config", type=Path, default=DEFAULT_STREAMING_PIPELINE_CONFIG, help="Pipeline YAML config.")
    parser.add_argument("--filter", choices=["balanced", "fast", "smooth", "raw"], default="balanced")
    parser.add_argument("--model", choices=["lite", "full"], default="lite", help="MediaPipe variant.")
    parser.add_argument("--delay-ms", type=float, default=60.0, help="SONIC live reference cursor delay (ms).")
    parser.add_argument("--width", type=int, default=640, help="Vision inference input width.")
    parser.add_argument("--mirror", action="store_true", help="Enable face-to-face Mirror Mode in stream pipeline.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable Mirror Mode in live GUI window.")

    # Simulated camera sensor options
    parser.add_argument("--target-fps", type=float, default=None, help="Simulated camera capture FPS.")
    parser.add_argument("--max-duration", type=float, default=None, help="Trim simulated camera stream (seconds).")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum simulated camera frames to read.")
    parser.add_argument("--drop-rate", type=float, default=0.0, help="Simulated camera frame drop probability [0, 1).")
    parser.add_argument("--jitter-ms", type=float, default=0.0, help="Simulated timestamp jitter std (ms).")
    parser.add_argument("--realtime", action="store_true", help="Pace simulated camera frames at wall-clock rate.")

    # Archive / output options (parity with video_to_movement.pipeline)
    parser.add_argument("--render-video", action="store_true", help="Render 4-panel simulation/comparison.mp4.")
    parser.add_argument("--runs-dir", type=Path, default=None, help="Root output directory (default: runs).")
    parser.add_argument("--experiment", type=str, default=None, help="Experiment folder under runs-dir.")
    parser.add_argument("--rl-policy", type=Path, default=None, help="Override SONIC ONNX checkpoint path.")

    # Interactive live window options
    parser.add_argument("--live", action="store_true", help="Open interactive live window instead of archiving run.")
    parser.add_argument("--panel-size", type=str, default="640x480", help="Live GUI per-panel size WxH.")
    parser.add_argument("--record", type=Path, default=None, help="Live GUI optional MP4 recording path.")
    parser.add_argument("--headless-frames", type=int, default=0, help="Live GUI headless smoke test frame count.")
    args = parser.parse_args()

    if args.camera is not None or args.live:
        if args.motion is not None:
            raise ValueError("--live mode requires --camera or --video (RGB frames).")
        _, _, cfgs = _resolve_configs(args.config)
        pw, ph = (int(x) for x in args.panel_size.lower().split("x"))
        source: int | str = int(args.camera) if args.camera is not None else str(args.video)
        run_live_demo(
            source=source,
            robot_config_path=cfgs["robot"],
            retarget_config_path=cfgs["retargeting"],
            control_config_path=cfgs["control"],
            model_variant=args.model,
            filter_preset=args.filter,
            delay_ms=args.delay_ms,
            mirror_mode=not args.no_mirror,
            input_width=args.width,
            panel_size=(pw, ph),
            record_path=args.record,
            headless_frames=args.headless_frames,
        )
        return

    scfg = StreamingPipelineConfig(
        pipeline_config_path=args.config,
        filter_preset=args.filter,
        vision_variant=args.model,
        vision_width=args.width,
        cursor_delay_s=args.delay_ms / 1000.0,
        mirror_mode=args.mirror,
        camera=SimulatedCameraConfig(
            target_fps=args.target_fps,
            realtime_pacing=args.realtime,
            max_duration_s=args.max_duration,
            max_frames=args.max_frames,
            drop_rate=args.drop_rate,
            timestamp_jitter_ms=args.jitter_ms,
        ),
        render_video=args.render_video,
        runs_dir=args.runs_dir,
        experiment=args.experiment,
        rl_policy=args.rl_policy,
    )

    if args.video is not None:
        result = (
            run_streaming_batch(video_target=args.video, cfg=scfg)
            if args.video.is_dir()
            else run_streaming_pipeline(video_path=args.video, cfg=scfg)
        )
    else:
        assert args.motion is not None
        result = (
            run_streaming_batch(motion_target=args.motion, cfg=scfg)
            if args.motion.is_dir()
            else run_streaming_pipeline(motion_path=args.motion, cfg=scfg)
        )

    pe = result.get("physical_execution")
    perf = result.get("performance")
    if isinstance(pe, dict) and isinstance(perf, dict):
        print(
            json.dumps(
                {
                    "run_dir": result.get("run_dir"),
                    "status": pe.get("status"),
                    "fell": pe.get("fell"),
                    "survived_steps": pe.get("survived_steps"),
                    "total_steps": pe.get("total_steps"),
                    "dof_tracking_rmse_rad": pe.get("dof_tracking_rmse_rad"),
                    "mean_foot_slip_per_step_m": pe.get("mean_foot_slip_per_step_m"),
                    "e2e_latency_ms": perf.get("e2e_latency_ms"),
                    "total_rtf": perf.get("total_rtf"),
                    "outputs": result.get("outputs"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(
            json.dumps(
                {
                    "summary_path": result.get("summary_path"),
                    "total": result.get("total"),
                    "succeeded": result.get("succeeded"),
                    "failed": result.get("failed"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
