"""End-to-end orchestrator for monocular dance video -> HumanMotionData."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from video_to_movement.common import HumanMotionData, estimate_smpl24_flight_clearance

from .backends.sam3dbody import SAM3DBodyBackend, lafan_bvh_to_smpl24_zup
from .config import SAM3DBODY_BACKEND, SAM3DBODY_INPUT_PADDING, VisionConfig, load_vision_config
from .io import save_human_motion
from .postprocess import stabilize_smpl24_zup
from .preprocess import pad_video_to_square, probe_video, resample_video_to_fps
from .skeleton import SMPL_24_JOINT_NAMES, compute_smpl24_orientations
from .store import (
    DEFAULT_RAW_VIDEOS_DIR,
    DEFAULT_VISION_STORE,
    discover_videos,
    load_cached_vision_motion,
    save_vision_cache_entry,
    vision_entry_dir,
)
from .visualize import render_preview_sheet, render_preview_video

DEFAULT_CONFIG_PATH = Path("config/robots/roban_s17/vision.yaml")


def extract_human_motion(
    video_path: str | Path,
    config_path: str | Path | None = DEFAULT_CONFIG_PATH,
    output_dir: str | Path | None = None,
    export_bvh: bool = True,
    render_preview: bool = True,
    render_video: bool = False,
    *,
    artifacts: dict[str, Path] | None = None,
) -> HumanMotionData:
    """Extract standardized Z-up HumanMotionData from a monocular RGB dance video."""
    src_video = Path(video_path)
    cfg = load_vision_config(config_path) if config_path else VisionConfig()

    if output_dir is None:
        scratch = Path("runs/standalone/vision")
        scratch.mkdir(parents=True, exist_ok=True)
        output_dir = mkdtemp(dir=scratch, prefix=f"{src_video.stem}-")
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    meta_in = probe_video(src_video)
    resampled_path = out_root / f"input_{int(round(cfg.target_fps))}fps.mp4"
    proc_video = resample_video_to_fps(
        src_video, resampled_path, target_fps=cfg.target_fps, src_meta=meta_in
    )
    processed_video = resampled_path.name if proc_video == resampled_path else None

    bvh_path = out_root / "motion_lafan1.bvh"
    backend = SAM3DBodyBackend(cfg.sam3dbody)
    with TemporaryDirectory(dir=out_root, prefix=".sam3dbody-") as directory:
        temporary_bvh = Path(directory) / bvh_path.name
        inference_video = pad_video_to_square(
            proc_video, Path(directory) / "inference_input.mp4", (meta_in.width, meta_in.height),
        )
        backend.extract_bvh(inference_video, temporary_bvh)
        smpl24_raw, bvh_fps, _ = lafan_bvh_to_smpl24_zup(temporary_bvh, cfg.postprocess)
        if export_bvh:
            temporary_bvh.replace(bvh_path)
    smpl24, foot_contact, root_transl = stabilize_smpl24_zup(
        smpl24_raw, fps=bvh_fps, post_cfg=cfg.postprocess, fc_cfg=cfg.foot_contact
    )
    flight_clr, is_air, _ = estimate_smpl24_flight_clearance(smpl24, fps=bvh_fps)
    global_orient, body_pose = compute_smpl24_orientations(smpl24)
    motion = HumanMotionData(
        fps=float(bvh_fps),
        model_type="smpl",
        root_transl=root_transl.astype(np.float32),
        global_orient=global_orient.astype(np.float32),
        body_pose=body_pose.astype(np.float32),
        betas=np.zeros((10,), dtype=np.float32),
        foot_contact=foot_contact.astype(np.float32),
        keypoints_3d=smpl24.astype(np.float32),
        metadata={
            "backend": SAM3DBODY_BACKEND,
            "smoothing": cfg.sam3dbody.smoothing,
            "bw_cutoff_hz": float(cfg.sam3dbody.bw_cutoff),
            "refined_pose": bool(cfg.sam3dbody.refined_pose),
            "source_video": str(src_video),
            "source_fps": meta_in.fps,
            "processed_video": processed_video,
            "inference_padding": SAM3DBODY_INPUT_PADDING,
            "coord_frame": "z_up",
            "keypoint_names": list(SMPL_24_JOINT_NAMES),
            "bvh_file": bvh_path.name if export_bvh else None,
            "flight_clearance_m": flight_clr.astype(np.float64).tolist(),
            "airborne_frame_ratio": float(np.mean(is_air)),
        },
    )

    written = {"human_motion_npz": save_human_motion(motion, out_root / "motion.npz")}
    if export_bvh:
        written["human_motion_bvh"] = bvh_path

    if render_preview:
        written["vision_preview"] = render_preview_sheet(
            video_path=proc_video,
            motion=motion,
            out_image_path=out_root / "preview_2d3d.jpg",
        )

    if render_video:
        written["vision_video"] = render_preview_video(
            video_path=proc_video,
            motion=motion,
            out_video_path=out_root / "preview_2d3d.mp4",
        )

    if artifacts is not None:
        artifacts.update(written)
    return motion


def extract_vision_batch(
    video_target: str | Path | list[str | Path],
    config_path: str | Path | None = DEFAULT_CONFIG_PATH,
    store_root: str | Path = DEFAULT_VISION_STORE,
    raw_videos_root: str | Path = DEFAULT_RAW_VIDEOS_DIR,
    *,
    force: bool = False,
    export_bvh: bool = True,
    render_preview: bool = True,
    render_video: bool = False,
    continue_on_error: bool = True,
) -> list[dict[str, str]]:
    """Batch-extract videos into the reusable vision cache, skipping valid hits unless force=True."""
    targets = video_target if isinstance(video_target, list) else [video_target]
    videos: list[Path] = []
    for target in targets:
        videos.extend(discover_videos(target))
    if not videos:
        raise ValueError("No videos found to extract.")

    results: list[dict[str, str]] = []
    for video in videos:
        entry_dir = vision_entry_dir(
            video_path=video,
            backend=SAM3DBODY_BACKEND,
            store_root=store_root,
            raw_videos_root=raw_videos_root,
        )
        if not force:
            cached = load_cached_vision_motion(
                video_path=video,
                backend=SAM3DBODY_BACKEND,
                store_root=store_root,
                raw_videos_root=raw_videos_root,
                require_current_preprocessing=True,
            )
            if cached is not None:
                results.append(
                    {
                        "video": str(video),
                        "entry_dir": str(entry_dir),
                        "motion_npz": str(entry_dir / "motion.npz"),
                        "status": "cached",
                    }
                )
                continue

        try:
            written: dict[str, Path] = {}
            motion = extract_human_motion(
                video_path=video,
                config_path=config_path,
                output_dir=entry_dir,
                export_bvh=export_bvh,
                render_preview=render_preview,
                render_video=render_video,
                artifacts=written,
            )
            save_vision_cache_entry(
                entry_dir=entry_dir,
                video_path=video,
                motion=motion,
                bvh_path=written.get("human_motion_bvh"),
                preview_path=written.get("vision_preview"),
                backend=SAM3DBODY_BACKEND,
            )
            results.append(
                {
                    "video": str(video),
                    "entry_dir": str(entry_dir),
                    "motion_npz": str(entry_dir / "motion.npz"),
                    "status": "extracted",
                }
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            results.append(
                {
                    "video": str(video),
                    "entry_dir": str(entry_dir),
                    "motion_npz": "",
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results
