"""Offscreen HUD, 3D human skeleton rendering, and multi-panel comparison video compositors."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Tuple

import cv2
import numpy as np

from video_to_movement.common import HumanMotionData, fit_frame

_SMPL24_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20), (20, 22),
    (9, 14), (14, 17), (17, 19), (19, 21), (21, 23),
)
_LEFT_CHAINS = {1, 4, 7, 13, 16, 18, 20}
_RIGHT_CHAINS = {2, 5, 8, 14, 17, 19, 21}

# Precomputed local floor grid offsets: 7 X-lines + 7 Y-lines = 14 segments (28 endpoints)
_GRID_VALS = np.linspace(-1.2, 1.2, 7, dtype=np.float64)
_GRID_LOCAL = np.vstack(
    [
        np.array(
            [[x, g, 0.0] for g in _GRID_VALS for x in (-1.2, 1.2)],
            dtype=np.float64,
        ),
        np.array(
            [[g, y, 0.0] for g in _GRID_VALS for y in (-1.2, 1.2)],
            dtype=np.float64,
        ),
    ]
)


def open_video_writer(out_path: Path, fps: float, size_wh: Tuple[int, int]) -> cv2.VideoWriter:
    """Open an mp4v VideoWriter and fail loudly if OpenCV cannot create the output file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(size_wh[0]), int(size_wh[1])),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out_path} ({size_wh} @ {fps}fps)")
    return writer


def transcode_h264(mp4_path: Path) -> None:
    """Re-encode an OpenCV mp4v file to H.264 yuv420p when ffmpeg/libx264 is available."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or not mp4_path.is_file():
        return
    tmp_path = mp4_path.with_name(f".{mp4_path.stem}_raw{mp4_path.suffix}")
    mp4_path.replace(tmp_path)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(tmp_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and mp4_path.is_file() and mp4_path.stat().st_size > 0:
        tmp_path.unlink(missing_ok=True)
    else:
        tmp_path.replace(mp4_path)


def draw_hud(
    bgr: np.ndarray, text: str, origin: Tuple[int, int] = (12, 28)
) -> np.ndarray:
    """Draw a readable dark-backed HUD label on a BGR video frame."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    x, y = int(origin[0]), int(origin[1])
    x0, y0 = max(0, x - 6), max(0, y - th - 6)
    x1, y1 = min(bgr.shape[1], x + tw + 6), min(bgr.shape[0], y + baseline + 4)
    if x1 > x0 and y1 > y0:
        roi = bgr[y0:y1, x0:x1]
        roi[:] = (roi.astype(np.float32) * 0.35 + 14.0).astype(np.uint8)
    cv2.putText(
        bgr,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return bgr


def render_contact_sheet(
    frames_rgb: List[Tuple[int, float, np.ndarray]],
    out_path: Path,
    title_prefix: str,
) -> Path:
    """Write a 2x3 JPEG contact sheet of sampled RGB rollout frames."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    for idx, t_s, rgb in frames_rgb:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        draw_hud(bgr, f"{title_prefix} t={t_s:.2f}s (f={idx})")
        tiles.append(bgr)

    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, 6, 3)]
    cv2.imwrite(str(out_path), np.vstack(rows))
    return out_path


def _resize_to_height(frame: np.ndarray, target_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = float(target_h) / float(max(h, 1))
    new_w = max(2, int(round(w * scale)) // 2 * 2)
    return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _source_panel_size(height: int) -> tuple[int, int]:
    return max(2, round(height * 16 / 9) // 2 * 2), height


def _advance_capture_to_time(
    cap: cv2.VideoCapture,
    cap_fps: float,
    cur_idx: int,
    cur_frame: Optional[np.ndarray],
    t_s: float,
) -> Tuple[int, Optional[np.ndarray]]:
    target_idx = max(0, int(round(t_s * cap_fps)))
    while cur_idx < target_idx:
        ok, nxt = cap.read()
        if not ok:
            break
        cur_frame = nxt
        cur_idx += 1
    return cur_idx, cur_frame


def _project_points_3d(
    pts: np.ndarray,
    lookat: np.ndarray,
    width: int,
    height: int,
    azimuth_deg: float = 148.0,
    elevation_deg: float = -14.0,
    distance: float = 2.6,
    fovy_deg: float = 45.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project Z-up 3D points using MuJoCo-matched free camera perspective."""
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    fwd = np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64
    )
    fwd /= max(np.linalg.norm(fwd), 1e-8)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= max(np.linalg.norm(right), 1e-8)
    up = np.cross(right, fwd)
    up /= max(np.linalg.norm(up), 1e-8)

    cam_pos = lookat - fwd * distance
    rel = np.asarray(pts, dtype=np.float64) - cam_pos[None, :]
    cx = rel @ right
    cy = rel @ up
    cz = np.maximum(rel @ fwd, 0.1)

    fy = (0.5 * height) / np.tan(np.deg2rad(fovy_deg) * 0.5)
    u = 0.5 * width + (cx / cz) * fy
    v = 0.5 * height - (cy / cz) * fy
    return np.column_stack([u, v]), cz


def _render_human_3d_panel(
    joints_3d: np.ndarray,
    foot_contact: Optional[np.ndarray],
    panel_wh: Tuple[int, int],
    title: str,
    t_s: float,
) -> np.ndarray:
    """Render 3D Z-up human skeleton from MuJoCo-matched camera with vectorized floor grid."""
    w, h = int(panel_wh[0]), int(panel_wh[1])
    panel = np.full((h, w, 3), 30, dtype=np.uint8)
    cx, cy = float(joints_3d[0, 0]), float(joints_3d[0, 1])
    lookat = np.array([cx, cy, 0.85], dtype=np.float64)

    # Batch all 28 floor grid endpoints + skeleton joints in a single projection call
    grid_world = _GRID_LOCAL + np.array([cx, cy, 0.0], dtype=np.float64)
    n_grid = grid_world.shape[0]
    all_pts = np.vstack([grid_world, np.asarray(joints_3d, dtype=np.float64)])
    all_uv, _ = _project_points_3d(all_pts, lookat, w, h)
    all_px = np.round(all_uv).astype(int)

    grid_px = all_px[:n_grid]
    for i in range(0, n_grid, 2):
        cv2.line(panel, tuple(grid_px[i]), tuple(grid_px[i + 1]), (58, 62, 66), 1, cv2.LINE_AA)

    px = all_px[n_grid:]
    for a, b in _SMPL24_EDGES:
        if a < len(px) and b < len(px):
            color = (
                (110, 235, 130)
                if a in _LEFT_CHAINS
                else ((90, 165, 255) if a in _RIGHT_CHAINS else (235, 235, 235))
            )
            cv2.line(panel, tuple(px[a]), tuple(px[b]), color, 3, cv2.LINE_AA)

    for j in range(min(len(px), 24)):
        cv2.circle(panel, tuple(px[j]), 4, (255, 255, 255), -1, cv2.LINE_AA)

    if foot_contact is not None:
        if foot_contact[0] > 0.5 and 10 < len(px):
            cv2.circle(panel, tuple(px[10]), 9, (90, 255, 110), 2, cv2.LINE_AA)
        if foot_contact[1] > 0.5 and 11 < len(px):
            cv2.circle(panel, tuple(px[11]), 9, (90, 255, 110), 2, cv2.LINE_AA)

    draw_hud(panel, f"{title} t={t_s:.2f}s", origin=(12, 28))
    return panel


def _make_placeholder_panel(panel_wh: Tuple[int, int], title: str, message: str) -> np.ndarray:
    w, h = int(panel_wh[0]), int(panel_wh[1])
    panel = np.full((h, w, 3), 28, dtype=np.uint8)
    draw_hud(panel, title, origin=(12, 28))
    draw_hud(panel, message, origin=(max(12, w // 2 - 120), h // 2))
    return panel


def render_side_by_side_comparison(
    source_video: str | Path,
    sim_video: str | Path,
    out_path: str | Path,
    title_left: str = "Human Dance",
    title_right: str = "Roban S17 (MuJoCo)",
    target_height: int = 480,
) -> Path:
    """Synchronize source dance video and rendered MuJoCo video side-by-side into H.264 MP4."""
    src_cap = cv2.VideoCapture(str(source_video))
    sim_cap = cv2.VideoCapture(str(sim_video))
    if not src_cap.isOpened():
        raise FileNotFoundError(f"Cannot open source video: {source_video}")
    if not sim_cap.isOpened():
        src_cap.release()
        raise FileNotFoundError(f"Cannot open simulation video: {sim_video}")

    sim_fps = float(sim_cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_fps = float(src_cap.get(cv2.CAP_PROP_FPS) or sim_fps)
    out = Path(out_path)
    writer: Optional[cv2.VideoWriter] = None
    src_idx = -1
    src_frame: Optional[np.ndarray] = None
    source_size = _source_panel_size(target_height)

    try:
        sim_idx = 0
        while True:
            ok_sim, sim_bgr = sim_cap.read()
            if not ok_sim:
                break
            t_s = sim_idx / max(sim_fps, 1e-6)
            src_idx, src_frame = _advance_capture_to_time(src_cap, src_fps, src_idx, src_frame, t_s)

            left = src_frame if src_frame is not None else np.zeros_like(sim_bgr)
            left_rs = fit_frame(left, source_size)
            right_rs = _resize_to_height(sim_bgr, target_height)
            draw_hud(left_rs, title_left, origin=(12, 28))
            draw_hud(right_rs, title_right, origin=(12, 56))

            combined = np.hstack([left_rs, right_rs])
            if writer is None:
                ch, cw = combined.shape[:2]
                writer = open_video_writer(out, sim_fps, (cw, ch))
            writer.write(combined)
            sim_idx += 1
    finally:
        src_cap.release()
        sim_cap.release()
        if writer is not None:
            writer.release()

    if out.is_file():
        transcode_h264(out)
    return out


def render_three_panel_comparison(
    source_video: str | Path,
    human_motion: HumanMotionData,
    sim_video: str | Path,
    out_path: str | Path,
    title_left: str = "Human Dance",
    title_mid: str = "Extracted 3D Human",
    title_right: str = "Roban S17 (MuJoCo)",
    target_height: int = 480,
) -> Path:
    """Synchronize raw video, extracted 3D human skeleton, and MuJoCo robot video into H.264 MP4."""
    if human_motion.keypoints_3d is None or len(human_motion.keypoints_3d) == 0:
        raise ValueError("Non-empty HumanMotionData.keypoints_3d is required for 3-panel comparison.")
    src_cap = cv2.VideoCapture(str(source_video))
    sim_cap = cv2.VideoCapture(str(sim_video))
    if not src_cap.isOpened():
        raise FileNotFoundError(f"Cannot open source video: {source_video}")
    if not sim_cap.isOpened():
        src_cap.release()
        raise FileNotFoundError(f"Cannot open simulation video: {sim_video}")

    sim_fps = float(sim_cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_fps = float(src_cap.get(cv2.CAP_PROP_FPS) or sim_fps)
    human_fps = float(human_motion.fps)
    kpts3d = np.asarray(human_motion.keypoints_3d, dtype=np.float64)
    fc_arr = (
        np.asarray(human_motion.foot_contact, dtype=np.float32)
        if human_motion.foot_contact is not None
        else None
    )
    t_human = kpts3d.shape[0]
    mid_wh = (max(2, (target_height * 4 // 3) // 2 * 2), int(target_height))
    source_size = _source_panel_size(target_height)

    out = Path(out_path)
    writer: Optional[cv2.VideoWriter] = None
    src_idx = -1
    src_frame: Optional[np.ndarray] = None

    try:
        sim_idx = 0
        while True:
            ok_sim, sim_bgr = sim_cap.read()
            if not ok_sim:
                break

            t_s = sim_idx / max(sim_fps, 1e-6)
            src_idx, src_frame = _advance_capture_to_time(src_cap, src_fps, src_idx, src_frame, t_s)

            h_idx = min(t_human - 1, max(0, int(round(t_s * human_fps))))
            left = src_frame if src_frame is not None else np.zeros_like(sim_bgr)
            left_rs = fit_frame(left, source_size)
            mid_rs = _render_human_3d_panel(
                kpts3d[h_idx],
                fc_arr[h_idx] if fc_arr is not None else None,
                mid_wh,
                title_mid,
                t_s,
            )
            right_rs = _resize_to_height(sim_bgr, target_height)
            draw_hud(left_rs, title_left, origin=(12, 28))
            draw_hud(right_rs, title_right, origin=(12, 56))

            combined = np.hstack([left_rs, mid_rs, right_rs])
            if writer is None:
                ch, cw = combined.shape[:2]
                writer = open_video_writer(out, sim_fps, (cw, ch))
            writer.write(combined)
            sim_idx += 1
    finally:
        src_cap.release()
        sim_cap.release()
        if writer is not None:
            writer.release()

    if out.is_file():
        transcode_h264(out)
    return out


def render_four_panel_comparison(
    *,
    kinematic_video: str | Path,
    out_path: str | Path,
    rl_video: str | Path | None = None,
    source_video: str | Path | None = None,
    human_motion: HumanMotionData | None = None,
    panel_size: Tuple[int, int] = (640, 480),
    titles: Tuple[str, str, str, str] = (
        "1. Human Video",
        "2. Vision 3D Pose",
        "3. Kinematic Ref",
        "4. RL Physics",
    ),
) -> Path:
    """Compose a single 2x2 H.264 video: Human Video | Vision 3D Pose / Kinematic Ref | RL Physics."""
    kin_cap = cv2.VideoCapture(str(kinematic_video))
    if not kin_cap.isOpened():
        raise FileNotFoundError(f"Cannot open kinematic simulation video: {kinematic_video}")

    rl_cap = cv2.VideoCapture(str(rl_video)) if rl_video is not None else None
    if rl_cap is not None and not rl_cap.isOpened():
        kin_cap.release()
        rl_cap.release()
        raise FileNotFoundError(f"Cannot open RL simulation video: {rl_video}")

    src_cap = (
        cv2.VideoCapture(str(source_video))
        if source_video is not None and Path(source_video).is_file()
        else None
    )
    if src_cap is not None and not src_cap.isOpened():
        src_cap.release()
        src_cap = None

    sim_fps = float(kin_cap.get(cv2.CAP_PROP_FPS) or 50.0)
    src_fps = float(src_cap.get(cv2.CAP_PROP_FPS) or sim_fps) if src_cap is not None else sim_fps
    rl_fps = float(rl_cap.get(cv2.CAP_PROP_FPS) or sim_fps) if rl_cap is not None else sim_fps
    kpts3d = (
        np.asarray(human_motion.keypoints_3d, dtype=np.float64)
        if human_motion is not None and human_motion.keypoints_3d is not None
        else None
    )
    fc_arr = (
        np.asarray(human_motion.foot_contact, dtype=np.float32)
        if human_motion is not None and human_motion.foot_contact is not None
        else None
    )
    human_fps = float(human_motion.fps) if human_motion is not None else sim_fps

    pw = max(2, int(panel_size[0]) // 2 * 2)
    ph = max(2, int(panel_size[1]) // 2 * 2)
    p_wh = (pw, ph)

    out = Path(out_path)
    writer: Optional[cv2.VideoWriter] = None
    src_idx = -1
    src_frame: Optional[np.ndarray] = None
    rl_idx = -1
    rl_frame: Optional[np.ndarray] = None

    try:
        frame_idx = 0
        while True:
            ok_kin, kin_bgr = kin_cap.read()
            if not ok_kin:
                break
            t_s = frame_idx / max(sim_fps, 1e-6)

            # Top-left: source human RGB video
            if src_cap is not None:
                src_idx, src_frame = _advance_capture_to_time(src_cap, src_fps, src_idx, src_frame, t_s)
                if src_frame is not None:
                    tl = fit_frame(src_frame, p_wh)
                    draw_hud(tl, f"{titles[0]} t={t_s:.2f}s", origin=(12, 28))
                else:
                    tl = _make_placeholder_panel(p_wh, titles[0], "No frame")
            else:
                tl = _make_placeholder_panel(p_wh, titles[0], "No source video")

            # Top-right: extracted 3D human skeleton
            if kpts3d is not None and len(kpts3d) > 0:
                h_idx = min(len(kpts3d) - 1, max(0, int(round(t_s * human_fps))))
                tr = _render_human_3d_panel(
                    kpts3d[h_idx],
                    fc_arr[h_idx] if fc_arr is not None else None,
                    p_wh,
                    titles[1],
                    t_s,
                )
            else:
                tr = _make_placeholder_panel(p_wh, titles[1], "No 3D keypoints")

            # Bottom-left: kinematic robot reference
            bl = fit_frame(kin_bgr, p_wh)

            # Bottom-right: closed-loop RL physics rollout (timestamp-synchronized)
            if rl_cap is not None:
                rl_idx, rl_frame = _advance_capture_to_time(rl_cap, rl_fps, rl_idx, rl_frame, t_s)
                if rl_frame is not None:
                    br = fit_frame(rl_frame, p_wh)
                else:
                    br = _make_placeholder_panel(p_wh, titles[3], "No RL frame")
            else:
                br = _make_placeholder_panel(p_wh, titles[3], "RL Skipped")

            top = np.hstack([tl, tr])
            bottom = np.hstack([bl, br])
            grid = np.vstack([top, bottom])
            grid[ph - 1 : ph + 1, :] = (70, 70, 70)
            grid[:, pw - 1 : pw + 1] = (70, 70, 70)

            if writer is None:
                gh, gw = grid.shape[:2]
                writer = open_video_writer(out, sim_fps, (gw, gh))
            writer.write(grid)
            frame_idx += 1
    finally:
        kin_cap.release()
        if rl_cap is not None:
            rl_cap.release()
        if src_cap is not None:
            src_cap.release()
        if writer is not None:
            writer.release()

    if out.is_file():
        transcode_h264(out)
    return out
