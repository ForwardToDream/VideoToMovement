"""End-to-end orchestrator for monocular dance video -> HumanMotionData."""

from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp
from typing import Optional

import numpy as np

from video_to_movement.common.schemas import HumanMotionData

from .backends.rtmw3d import RTMW3DBackend
from .backends.sam3dbody import SAM3DBodyBackend, lafan_bvh_to_smpl24_zup
from .config import VisionConfig, load_vision_config
from .io import save_human_motion
from .postprocess import (
    align_inplace_ground_and_root,
    estimate_foot_contact,
    estimate_smpl24_foot_contact,
)
from .preprocess import probe_video, resample_video_to_fps
from .skeleton import (
    SMPL_24_JOINT_NAMES,
    coco133_to_smpl24,
    compute_smpl24_orientations,
    export_lafan1_bvh,
    unproject_rtmw3d_to_zup,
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
        src_video, resampled_path, target_fps=cfg.target_fps
    )
    processed_video = resampled_path.name if proc_video == resampled_path else None

    kpts_2d: Optional[np.ndarray] = None
    scores_2d: Optional[np.ndarray] = None
    bvh_path = out_root / "motion_lafan1.bvh"

    if cfg.primary_backend == "sam3dbody":
        backend = SAM3DBodyBackend(cfg.sam3dbody)
        backend.extract_bvh(proc_video, bvh_path)
        smpl24, bvh_fps, root_transl = lafan_bvh_to_smpl24_zup(bvh_path, cfg.postprocess)
        global_orient, body_pose = compute_smpl24_orientations(smpl24)
        foot_contact = estimate_smpl24_foot_contact(
            smpl24, fps=bvh_fps, cfg=cfg.foot_contact
        )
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
                "backend": "sam3dbody",
                "smoothing": cfg.sam3dbody.smoothing,
                "bw_cutoff_hz": float(cfg.sam3dbody.bw_cutoff),
                "refined_pose": bool(cfg.sam3dbody.refined_pose),
                "source_video": str(src_video),
                "source_fps": meta_in.fps,
                "processed_video": processed_video,
                "coord_frame": "z_up",
                "keypoint_names": list(SMPL_24_JOINT_NAMES),
                "bvh_file": bvh_path.name,
            },
        )
    elif cfg.primary_backend == "rtmw3d":
        backend = RTMW3DBackend(cfg.rtmw3d)
        raw = backend.extract(proc_video, fps=cfg.target_fps)
        kpts_2d = raw.keypoints_2d
        scores_2d = raw.scores

        kpts_133_zup = unproject_rtmw3d_to_zup(
            keypoints_2d=raw.keypoints_2d,
            raw_z_rel_m=raw.keypoints_3d[..., 2],
            image_size_wh=raw.image_size_wh,
            scores=raw.scores,
        )
        aligned_133_zup, root_transl = align_inplace_ground_and_root(
            kpts_133_zup, cfg=cfg.postprocess, fps=raw.fps
        )
        smpl24 = coco133_to_smpl24(aligned_133_zup, scores=raw.scores)
        global_orient, body_pose = compute_smpl24_orientations(smpl24)
        foot_contact = estimate_foot_contact(
            aligned_133_zup, fps=raw.fps, cfg=cfg.foot_contact
        )
        motion = HumanMotionData(
            fps=float(raw.fps),
            model_type="smpl",
            root_transl=root_transl.astype(np.float32),
            global_orient=global_orient.astype(np.float32),
            body_pose=body_pose.astype(np.float32),
            betas=np.zeros((10,), dtype=np.float32),
            foot_contact=foot_contact.astype(np.float32),
            keypoints_3d=smpl24.astype(np.float32),
            metadata={
                **raw.metadata,
                "source_video": str(src_video),
                "source_fps": meta_in.fps,
                "processed_video": processed_video,
                "coord_frame": "z_up",
                "keypoint_names": list(SMPL_24_JOINT_NAMES),
                "mean_keypoint_score": float(np.mean(raw.scores[:, :23])),
            },
        )
        if export_bvh:
            export_lafan1_bvh(
                smpl24=smpl24,
                global_orient=global_orient,
                body_pose=body_pose,
                root_transl=root_transl,
                fps=motion.fps,
                output_path=bvh_path,
            )
    else:
        raise ValueError(
            f"Unsupported primary_backend={cfg.primary_backend!r}. "
            "Use 'sam3dbody' or 'rtmw3d', or load precomputed GVHMR outputs via load_gvhmr_results()."
        )

    save_human_motion(motion, out_root / "motion.npz")

    if render_preview:
        render_preview_sheet(
            video_path=proc_video,
            motion=motion,
            out_image_path=out_root / "preview_2d3d.jpg",
            keypoints_2d=kpts_2d,
            scores=scores_2d,
        )

    if render_video:
        render_preview_video(
            video_path=proc_video,
            motion=motion,
            out_video_path=out_root / "preview_2d3d.mp4",
            keypoints_2d=kpts_2d,
            scores=scores_2d,
        )

    return motion
