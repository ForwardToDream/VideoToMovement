"""OpenCV-based 2D+3D diagnostic visualization for extracted HumanMotionData."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Iterable, Tuple

import cv2
import numpy as np

from video_to_movement.common.schemas import HumanMotionData

# SMPL-24 skeleton bones (parent, child)
_SMPL24_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20), (20, 22),
    (9, 14), (14, 17), (17, 19), (19, 21), (21, 23),
)

# COCO-17 body edges + feet (17..22)
_COCO_EDGES: Tuple[Tuple[int, int], ...] = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (17, 19),
    (16, 20), (16, 22), (20, 22),
)


def _draw_2d_panel(
    frame_bgr: np.ndarray,
    kpts_2d: np.ndarray | None,
    scores: np.ndarray | None,
    foot_contact: np.ndarray | None,
    frame_idx: int,
    fps: float,
    out_wh: tuple[int, int] = (480, 270),
) -> np.ndarray:
    canvas = frame_bgr.copy()
    if kpts_2d is not None:
        for i, j in _COCO_EDGES:
            if i < kpts_2d.shape[0] and j < kpts_2d.shape[0]:
                ok = True if scores is None else (scores[i] > 0.2 and scores[j] > 0.2)
                if ok:
                    p1 = tuple(np.round(kpts_2d[i]).astype(int))
                    p2 = tuple(np.round(kpts_2d[j]).astype(int))
                    cv2.line(canvas, p1, p2, (0, 220, 255), 3, cv2.LINE_AA)
        for k in range(min(23, kpts_2d.shape[0])):
            if scores is None or scores[k] > 0.2:
                p = tuple(np.round(kpts_2d[k]).astype(int))
                color = (80, 255, 120) if k in (15, 17, 19) else ((255, 140, 80) if k in (16, 20, 22) else (0, 180, 255))
                cv2.circle(canvas, p, 5, color, -1, cv2.LINE_AA)

    panel = cv2.resize(canvas, out_wh, interpolation=cv2.INTER_AREA)
    cv2.putText(
        panel,
        f"t={frame_idx / max(fps, 1e-3):.2f}s (f={frame_idx})",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if foot_contact is not None:
        lc = "ON" if foot_contact[0] > 0.5 else "OFF"
        rc = "ON" if foot_contact[1] > 0.5 else "OFF"
        cv2.putText(
            panel,
            f"Contact L:{lc} R:{rc}",
            (10, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (120, 255, 140) if (foot_contact[0] > 0.5 or foot_contact[1] > 0.5) else (180, 180, 255),
            2,
            cv2.LINE_AA,
        )
    return panel


def _draw_3d_panel(
    joints_3d: np.ndarray,
    foot_contact: np.ndarray | None,
    panel_wh: tuple[int, int] = (480, 270),
) -> np.ndarray:
    """Render front (Y-Z) and side (X-Z) orthographic Z-up views side by side."""
    w, h = panel_wh
    panel = np.full((h, w, 3), 24, dtype=np.uint8)
    half_w = w // 2
    cv2.line(panel, (half_w, 0), (half_w, h), (70, 70, 70), 1)

    # Front view: horiz = +Y (matches RGB image left-to-right), vert = Z
    # Side view:  horiz = +X (forward toward right), vert = Z
    scale = float(h) * 0.42  # ~2.3m vertical span
    z_base = int(h * 0.86)

    for view_idx, (title, h_coords, cx) in enumerate(
        (
            ("Front (+Y, +Z)", joints_3d[:, 1], half_w // 2),
            ("Side (+X, +Z)", joints_3d[:, 0], half_w + half_w // 2),
        )
    ):
        # Ground plane z=0
        cv2.line(panel, (view_idx * half_w + 12, z_base), ((view_idx + 1) * half_w - 12, z_base), (90, 130, 90), 2)
        cv2.putText(panel, title, (view_idx * half_w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)

        px = np.round(cx + h_coords * scale).astype(int)
        pz = np.round(z_base - joints_3d[:, 2] * scale).astype(int)

        for a, b in _SMPL24_EDGES:
            color = (120, 220, 140) if a in (1, 4, 7, 13, 16, 18, 20) else ((120, 170, 255) if a in (2, 5, 8, 14, 17, 19, 21) else (220, 220, 220))
            cv2.line(panel, (int(px[a]), int(pz[a])), (int(px[b]), int(pz[b])), color, 2, cv2.LINE_AA)
        for j in range(joints_3d.shape[0]):
            cv2.circle(panel, (int(px[j]), int(pz[j])), 3, (255, 255, 255), -1, cv2.LINE_AA)

        if foot_contact is not None:
            if foot_contact[0] > 0.5:
                cv2.circle(panel, (int(px[10]), int(pz[10])), 6, (80, 255, 80), 2)
            if foot_contact[1] > 0.5:
                cv2.circle(panel, (int(px[11]), int(pz[11])), 6, (80, 255, 80), 2)

    return panel


def render_preview_sheet(
    video_path: str | Path,
    motion: HumanMotionData,
    out_image_path: str | Path,
    keypoints_2d: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    ratios: Iterable[float] = (0.15, 0.30, 0.45, 0.60, 0.75, 0.90),
) -> Path:
    """Render a 2x3 (or 3x2) contact sheet combining 2D overlay and 3D Z-up skeleton."""
    if motion.keypoints_3d is None:
        raise ValueError("HumanMotionData.keypoints_3d is required for visualization.")

    t_len = motion.keypoints_3d.shape[0]
    indices = [min(t_len - 1, max(0, int(round(r * (t_len - 1))))) for r in ratios]

    cap = cv2.VideoCapture(str(video_path))
    tiles = []
    try:
        for f_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok:
                frame = np.zeros((540, 960, 3), dtype=np.uint8)
            k2 = keypoints_2d[f_idx] if keypoints_2d is not None else None
            sc = scores[f_idx] if scores is not None else None
            fc = motion.foot_contact[f_idx] if motion.foot_contact is not None else None
            p2 = _draw_2d_panel(frame, k2, sc, fc, f_idx, motion.fps)
            p3 = _draw_3d_panel(motion.keypoints_3d[f_idx], fc)
            tiles.append(np.hstack([p2, p3]))
    finally:
        cap.release()

    # Stack as 3 rows x 2 cols
    rows = []
    for i in range(0, len(tiles), 2):
        pair = tiles[i : i + 2]
        if len(pair) == 1:
            pair.append(np.zeros_like(pair[0]))
        rows.append(np.hstack(pair))
    grid = np.vstack(rows)

    out_path = Path(out_image_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return out_path


def render_preview_video(
    video_path: str | Path,
    motion: HumanMotionData,
    out_video_path: str | Path,
    keypoints_2d: np.ndarray | None = None,
    scores: np.ndarray | None = None,
) -> Path:
    """Render side-by-side 2D+3D diagnostic MP4 video."""
    if motion.keypoints_3d is None:
        raise ValueError("HumanMotionData.keypoints_3d is required for visualization.")

    out_path = Path(out_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, motion.fps, (960, 270))
    t_len = motion.keypoints_3d.shape[0]
    try:
        for f_idx in range(t_len):
            ok, frame = cap.read()
            if not ok:
                break
            k2 = keypoints_2d[f_idx] if keypoints_2d is not None else None
            sc = scores[f_idx] if scores is not None else None
            fc = motion.foot_contact[f_idx] if motion.foot_contact is not None else None
            p2 = _draw_2d_panel(frame, k2, sc, fc, f_idx, motion.fps)
            p3 = _draw_3d_panel(motion.keypoints_3d[f_idx], fc)
            writer.write(np.hstack([p2, p3]))
    finally:
        cap.release()
        writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None and out_path.is_file():
        tmp = out_path.with_name(f".{out_path.stem}_raw{out_path.suffix}")
        out_path.replace(tmp)
        res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            tmp.unlink(missing_ok=True)
        else:
            tmp.replace(out_path)
    return out_path
