"""End-to-end orchestrator for monocular dance video -> HumanMotionData."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from video_to_movement.common import HumanMotionData, estimate_smpl24_flight_clearance

from .backends.sam3dbody import SAM3DBodyBackend, lafan_bvh_to_smpl24_zup
from .config import (
    SAM3DBODY_BACKEND,
    SAM3DBODY_INPUT_PADDING,
    VISION_POSTPROCESS_VERSION,
    VisionConfig,
    load_vision_config,
    vision_inference_fingerprint,
    vision_inference_params,
    vision_postprocess_fingerprint,
)
from .io import load_human_motion, save_human_motion
from .postprocess import stabilize_smpl24_zup
from .preprocess import pad_video_to_square, probe_video, resample_video_to_fps
from .skeleton import SMPL_24_JOINT_NAMES, compute_smpl24_orientations
from .store import (
    DEFAULT_RAW_VIDEOS_DIR,
    DEFAULT_VISION_STORE,
    discover_videos,
    file_sha256,
    load_cached_vision_bvh,
    load_cached_vision_motion,
    read_vision_meta,
    save_vision_cache_entry,
    vision_entry_dir,
)
from .visualize import render_preview_sheet, render_preview_video

DEFAULT_CONFIG_PATH = Path("config/robots/roban_s17/vision.yaml")


def postprocess_lafan_bvh(
    bvh_path: str | Path,
    cfg: VisionConfig,
    *,
    source_video: str | Path | None = None,
    source_fps: float | None = None,
    processed_video: str | None = None,
    bvh_file_name: str | None = "motion_lafan1.bvh",
    inference_params: dict[str, object] | None = None,
    inference_fingerprint: str | None = None,
) -> HumanMotionData:
    """Layer-2 CPU postprocessing: convert a raw SAM3DBody LAFAN1 BVH into standardized HumanMotionData."""
    bvh = Path(bvh_path)
    smpl24_raw, bvh_fps, _ = lafan_bvh_to_smpl24_zup(bvh, cfg.postprocess)
    smpl24, foot_contact, root_transl = stabilize_smpl24_zup(
        smpl24_raw, fps=bvh_fps, post_cfg=cfg.postprocess, fc_cfg=cfg.foot_contact
    )
    flight_clr, is_air, _ = estimate_smpl24_flight_clearance(smpl24, fps=bvh_fps)
    global_orient, body_pose = compute_smpl24_orientations(smpl24)
    inf_params = dict(inference_params) if inference_params is not None else vision_inference_params(cfg)
    inf_fp = (
        inference_fingerprint
        if inference_fingerprint is not None
        else vision_inference_fingerprint(cfg)
    )
    return HumanMotionData(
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
            "smoothing": str(inf_params.get("smoothing", cfg.sam3dbody.smoothing)),
            "bw_cutoff_hz": float(inf_params.get("bw_cutoff", cfg.sam3dbody.bw_cutoff)),
            "refined_pose": bool(inf_params.get("refined_pose", cfg.sam3dbody.refined_pose)),
            "source_video": str(source_video) if source_video is not None else None,
            "source_fps": float(source_fps) if source_fps is not None else float(bvh_fps),
            "processed_video": processed_video,
            "inference_padding": str(inf_params.get("inference_padding", SAM3DBODY_INPUT_PADDING)),
            "inference_params": inf_params,
            "inference_fingerprint": inf_fp,
            "bvh_sha256": file_sha256(bvh) if bvh.is_file() else None,
            "postprocess_version": VISION_POSTPROCESS_VERSION,
            "postprocess_fingerprint": vision_postprocess_fingerprint(cfg),
            "coord_frame": "z_up",
            "keypoint_names": list(SMPL_24_JOINT_NAMES),
            "bvh_file": bvh_file_name,
            "flight_clearance_m": flight_clr.astype(np.float64).tolist(),
            "airborne_frame_ratio": float(np.mean(is_air)),
        },
    )


def repostprocess_cached_bvh(
    entry_dir: str | Path,
    video_path: str | Path,
    config_path: str | Path | None = DEFAULT_CONFIG_PATH,
    *,
    render_preview: bool = False,
) -> HumanMotionData:
    """Refresh Layer-2 motion.npz from a cached Layer-1 BVH while preserving Layer-1 inference provenance."""
    entry = Path(entry_dir)
    bvh_file = entry / "motion_lafan1.bvh"
    if not bvh_file.is_file():
        raise FileNotFoundError(f"Cached BVH not found: {bvh_file}")
    cfg = load_vision_config(config_path) if config_path else VisionConfig()

    # Preserve original Layer-1 inference provenance instead of overwriting with new inference settings.
    old_meta = read_vision_meta(entry) or {}
    old_mmeta: dict[str, object] = {}
    if (entry / "motion.npz").is_file():
        old_mmeta = load_human_motion(entry / "motion.npz").metadata or {}
    preserved_params = old_meta.get("inference_params") or old_mmeta.get("inference_params")
    preserved_fp = old_meta.get("inference_fingerprint") or old_mmeta.get("inference_fingerprint")
    if preserved_params is None:
        # Reconstruct exact legacy v1 inference provenance from stored metadata + default SAM3DBody params.
        preserved_params = vision_inference_params(VisionConfig())
        if "smoothing" in old_mmeta:
            preserved_params["smoothing"] = str(old_mmeta["smoothing"])
        if "bw_cutoff_hz" in old_mmeta:
            preserved_params["bw_cutoff"] = float(old_mmeta["bw_cutoff_hz"])
        if "refined_pose" in old_mmeta:
            preserved_params["refined_pose"] = bool(old_mmeta["refined_pose"])
        if "inference_padding" in old_mmeta:
            preserved_params["inference_padding"] = str(old_mmeta["inference_padding"])
        import hashlib
        import json

        preserved_fp = hashlib.sha256(
            json.dumps(preserved_params, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]

    src_video = Path(video_path)
    src_fps: float | None = None
    if old_mmeta.get("source_fps") is not None:
        src_fps = float(old_mmeta["source_fps"])
    elif src_video.is_file():
        try:
            src_fps = probe_video(src_video).fps
        except (OSError, RuntimeError):
            src_fps = None

    motion = postprocess_lafan_bvh(
        bvh_file,
        cfg,
        source_video=src_video,
        source_fps=src_fps,
        bvh_file_name=bvh_file.name,
        inference_params=preserved_params,
        inference_fingerprint=str(preserved_fp) if preserved_fp is not None else None,
    )
    preview_path: Path | None = entry / "preview_2d3d.jpg"
    if render_preview and src_video.is_file():
        preview_path = render_preview_sheet(
            video_path=src_video,
            motion=motion,
            out_image_path=entry / "preview_2d3d.jpg",
        )
    elif not preview_path.is_file():
        preview_path = None
    save_vision_cache_entry(
        entry_dir=entry,
        video_path=src_video,
        motion=motion,
        bvh_path=bvh_file,
        preview_path=preview_path,
        backend=SAM3DBODY_BACKEND,
    )
    return motion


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
        motion = postprocess_lafan_bvh(
            temporary_bvh,
            cfg,
            source_video=src_video,
            source_fps=meta_in.fps,
            processed_video=processed_video,
            bvh_file_name=bvh_path.name if export_bvh else None,
        )
        if export_bvh:
            temporary_bvh.replace(bvh_path)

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

    cfg = load_vision_config(config_path) if config_path else VisionConfig()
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
                require_current_postprocess=True,
                vision_config=cfg,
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

            cached_bvh = load_cached_vision_bvh(
                video_path=video,
                backend=SAM3DBODY_BACKEND,
                store_root=store_root,
                raw_videos_root=raw_videos_root,
                require_current_preprocessing=True,
                vision_config=cfg,
            )
            if cached_bvh is not None:
                try:
                    repostprocess_cached_bvh(
                        entry_dir=cached_bvh[1],
                        video_path=video,
                        config_path=config_path,
                        render_preview=False,
                    )
                    results.append(
                        {
                            "video": str(video),
                            "entry_dir": str(entry_dir),
                            "motion_npz": str(entry_dir / "motion.npz"),
                            "status": "repostprocessed",
                        }
                    )
                    continue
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
