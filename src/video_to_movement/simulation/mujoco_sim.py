"""MuJoCo kinematic playback and 500Hz physics rollout with offscreen preview rendering."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable, List, Optional, Tuple

import cv2
import mujoco as mj
import mujoco.viewer
import numpy as np

from video_to_movement.common.schemas import RobotTrajectoryData


@dataclass
class SimulationResult:
    """Outputs and stability diagnostics from a MuJoCo kinematic or physics rollout."""

    mode: str
    fps: float
    sim_root_pos: np.ndarray  # (T, 3)
    sim_root_rot_xyzw: np.ndarray  # (T, 4)
    sim_dof_pos: np.ndarray  # (T, N_dof)
    sim_dof_vel: np.ndarray  # (T, N_dof)
    sim_com_pos: np.ndarray  # (T, 3)
    foot_pos_l: np.ndarray  # (T, 3)
    foot_pos_r: np.ndarray  # (T, 3)
    torque_saturation_rate: float
    survived_steps: int
    total_steps: int
    fell_at_step: Optional[int]
    preview_image_path: Optional[Path] = None
    video_path: Optional[Path] = None


def _make_tracking_camera(lookat_xy: np.ndarray, distance: float) -> mj.MjvCamera:
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 148.0
    cam.elevation = -14.0
    cam.distance = float(distance)
    cam.lookat[:] = [float(lookat_xy[0]), float(lookat_xy[1]), 0.65]
    return cam


def _transcode_h264(mp4_path: Path) -> None:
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


def _draw_hud(
    bgr: np.ndarray, text: str, origin: Tuple[int, int] = (12, 28)
) -> np.ndarray:
    """Draw a readable dark-backed HUD label on a BGR video frame."""
    cv2.putText(
        bgr,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        bgr,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return bgr


def _ensure_offscreen_size(model: mj.MjModel, width: int, height: int) -> None:
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))


def _render_contact_sheet(
    frames_rgb: List[Tuple[int, float, np.ndarray]],
    out_path: Path,
    title_prefix: str,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    for idx, t_s, rgb in frames_rgb:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        _draw_hud(bgr, f"{title_prefix} t={t_s:.2f}s (f={idx})")
        tiles.append(bgr)

    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, 6, 3)]
    cv2.imwrite(str(out_path), np.vstack(rows))
    return out_path


def _base_tilt_rad(quat_wxyz: np.ndarray) -> float:
    mat = np.zeros(9, dtype=np.float64)
    mj.mju_quat2Mat(mat, quat_wxyz)
    up_z = float(np.clip(mat[8], -1.0, 1.0))
    return float(np.arccos(up_z))


def run_kinematic_playback(
    traj: RobotTrajectoryData,
    mjcf_xml: str | Path,
    output_dir: str | Path | None = None,
    render_preview: bool = True,
    render_video: bool = False,
    camera_distance: float = 2.0,
    render_size: Tuple[int, int] = (640, 480),
) -> SimulationResult:
    """Replay RobotTrajectoryData kinematically in MuJoCo to extract CoM, feet, and renders."""
    model = mj.MjModel.from_xml_path(str(mjcf_xml))
    data = mj.MjData(model)

    l_foot_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "leg_l6_link")
    r_foot_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "leg_r6_link")

    t_len = traj.root_pos.shape[0]
    n_dof = traj.dof_pos.shape[1]
    com_pos = np.zeros((t_len, 3), dtype=np.float64)
    foot_l = np.zeros((t_len, 3), dtype=np.float64)
    foot_r = np.zeros((t_len, 3), dtype=np.float64)

    rr_wxyz = (
        traj.root_rot[:, [3, 0, 1, 2]] if traj.quat_order == "xyzw" else traj.root_rot
    )
    sample_indices = sorted(
        {min(t_len - 1, max(0, int(round(r * (t_len - 1))))) for r in (0.10, 0.28, 0.46, 0.64, 0.82, 0.96)}
    )
    sampled_frames: List[Tuple[int, float, np.ndarray]] = []

    vid_w, vid_h = int(render_size[0]), int(render_size[1])
    renderer = None
    if render_preview or render_video:
        _ensure_offscreen_size(model, vid_w, vid_h)
        renderer = mj.Renderer(model, height=vid_h, width=vid_w)
    writer = None
    vid_path: Optional[Path] = None
    if render_video and output_dir is not None:
        vid_path = Path(output_dir) / "sim_kinematic.mp4"
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), traj.fps, (vid_w, vid_h))

    try:
        for t in range(t_len):
            data.qpos[:3] = traj.root_pos[t]
            data.qpos[3:7] = rr_wxyz[t]
            data.qpos[7 : 7 + n_dof] = traj.dof_pos[t]
            mj.mj_forward(model, data)

            com_pos[t] = data.subtree_com[0].copy()
            foot_l[t] = data.xpos[l_foot_bid].copy()
            foot_r[t] = data.xpos[r_foot_bid].copy()

            if renderer is not None and (render_video or t in sample_indices):
                cam = _make_tracking_camera(traj.root_pos[t, :2], camera_distance)
                renderer.update_scene(data, camera=cam)
                rgb = renderer.render()
                if t in sample_indices:
                    sampled_frames.append((t, t / traj.fps, rgb.copy()))
                if writer is not None:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    _draw_hud(bgr, f"Kinematic t={t / traj.fps:.2f}s")
                    writer.write(bgr)
    finally:
        if renderer is not None:
            renderer.close()
        if writer is not None:
            writer.release()

    if vid_path is not None:
        _transcode_h264(vid_path)

    preview_path: Optional[Path] = None
    if render_preview and sampled_frames and output_dir is not None:
        preview_path = _render_contact_sheet(
            sampled_frames,
            Path(output_dir) / "sim_kinematic_preview.jpg",
            "Kinematic",
        )

    return SimulationResult(
        mode="kinematic",
        fps=float(traj.fps),
        sim_root_pos=traj.root_pos.copy(),
        sim_root_rot_xyzw=(
            traj.root_rot.copy()
            if traj.quat_order == "xyzw"
            else traj.root_rot[:, [1, 2, 3, 0]].copy()
        ),
        sim_dof_pos=traj.dof_pos.copy(),
        sim_dof_vel=(
            traj.dof_vel.copy()
            if traj.dof_vel is not None
            else np.gradient(traj.dof_pos, 1.0 / traj.fps, axis=0)
        ),
        sim_com_pos=com_pos,
        foot_pos_l=foot_l,
        foot_pos_r=foot_r,
        torque_saturation_rate=0.0,
        survived_steps=t_len,
        total_steps=t_len,
        fell_at_step=None,
        preview_image_path=preview_path,
        video_path=vid_path,
    )


def run_physics_rollout(
    traj: RobotTrajectoryData,
    mjcf_xml: str | Path,
    compute_ctrl_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    sim_dt: float = 0.002,
    fall_min_base_height_m: float = 0.45,
    fall_max_roll_pitch_rad: float = 0.70,
    output_dir: str | Path | None = None,
    render_preview: bool = True,
    render_video: bool = False,
    camera_distance: float = 2.0,
    render_size: Tuple[int, int] = (640, 480),
) -> SimulationResult:
    """Run closed-loop 500 Hz MuJoCo physics simulation using compute_ctrl_fn(q, qd, q_des, qd_des)."""
    model = mj.MjModel.from_xml_path(str(mjcf_xml))
    model.opt.timestep = float(sim_dt)
    data = mj.MjData(model)

    l_foot_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "leg_l6_link")
    r_foot_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "leg_r6_link")

    t_len = traj.root_pos.shape[0]
    n_dof = traj.dof_pos.shape[1]
    ctrl_dt = 1.0 / float(traj.fps)
    decimation = max(1, int(round(ctrl_dt / sim_dt)))

    rr_wxyz = (
        traj.root_rot[:, [3, 0, 1, 2]] if traj.quat_order == "xyzw" else traj.root_rot
    )
    qd_ref = (
        traj.dof_vel
        if traj.dof_vel is not None
        else np.gradient(traj.dof_pos, ctrl_dt, axis=0)
    )

    # Initialize robot cleanly at frame 0 pose
    data.qpos[:3] = traj.root_pos[0]
    data.qpos[3:7] = rr_wxyz[0]
    data.qpos[7 : 7 + n_dof] = traj.dof_pos[0]
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    sim_root_pos = np.zeros((t_len, 3), dtype=np.float64)
    sim_root_rot = np.zeros((t_len, 4), dtype=np.float64)
    sim_dof_pos = np.zeros((t_len, n_dof), dtype=np.float64)
    sim_dof_vel = np.zeros((t_len, n_dof), dtype=np.float64)
    sim_com_pos = np.zeros((t_len, 3), dtype=np.float64)
    foot_l = np.zeros((t_len, 3), dtype=np.float64)
    foot_r = np.zeros((t_len, 3), dtype=np.float64)

    sample_indices = sorted(
        {min(t_len - 1, max(0, int(round(r * (t_len - 1))))) for r in (0.05, 0.15, 0.30, 0.50, 0.75, 0.95)}
    )
    sampled_frames: List[Tuple[int, float, np.ndarray]] = []
    vid_w, vid_h = int(render_size[0]), int(render_size[1])
    renderer = None
    if render_preview or render_video:
        _ensure_offscreen_size(model, vid_w, vid_h)
        renderer = mj.Renderer(model, height=vid_h, width=vid_w)
    writer = None
    vid_path: Optional[Path] = None
    if render_video and output_dir is not None:
        vid_path = Path(output_dir) / "sim_physics.mp4"
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), traj.fps, (vid_w, vid_h))

    sat_count = 0
    total_ctrl_elements = 0
    fell_at_step: Optional[int] = None
    survived_steps = 0

    try:
        for t in range(t_len):
            q_des = traj.dof_pos[t]
            qd_des = qd_ref[t]
            for _ in range(decimation):
                ctrl, sat = compute_ctrl_fn(
                    data.qpos[7 : 7 + n_dof],
                    data.qvel[6 : 6 + n_dof],
                    q_des,
                    qd_des,
                )
                data.ctrl[:] = ctrl
                sat_count += int(np.sum(sat))
                total_ctrl_elements += int(sat.size)
                mj.mj_step(model, data)

            sim_root_pos[t] = data.qpos[:3].copy()
            sim_root_rot[t] = data.qpos[[4, 5, 6, 3]].copy()
            sim_dof_pos[t] = data.qpos[7 : 7 + n_dof].copy()
            sim_dof_vel[t] = data.qvel[6 : 6 + n_dof].copy()
            sim_com_pos[t] = data.subtree_com[0].copy()
            foot_l[t] = data.xpos[l_foot_bid].copy()
            foot_r[t] = data.xpos[r_foot_bid].copy()

            tilt = _base_tilt_rad(data.qpos[3:7])
            if fell_at_step is None:
                if data.qpos[2] < fall_min_base_height_m or tilt > fall_max_roll_pitch_rad:
                    fell_at_step = t
                else:
                    survived_steps += 1

            if renderer is not None and (render_video or t in sample_indices):
                cam = _make_tracking_camera(data.qpos[:2], camera_distance)
                renderer.update_scene(data, camera=cam)
                rgb = renderer.render()
                if t in sample_indices:
                    sampled_frames.append((t, t / traj.fps, rgb.copy()))
                if writer is not None:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    _draw_hud(bgr, f"Physics PD t={t / traj.fps:.2f}s")
                    writer.write(bgr)
    finally:
        if renderer is not None:
            renderer.close()
        if writer is not None:
            writer.release()

    if vid_path is not None:
        _transcode_h264(vid_path)

    preview_path: Optional[Path] = None
    if render_preview and sampled_frames and output_dir is not None:
        preview_path = _render_contact_sheet(
            sampled_frames,
            Path(output_dir) / "sim_physics_preview.jpg",
            "Physics PD",
        )

    return SimulationResult(
        mode="physics_pd",
        fps=float(traj.fps),
        sim_root_pos=sim_root_pos,
        sim_root_rot_xyzw=sim_root_rot,
        sim_dof_pos=sim_dof_pos,
        sim_dof_vel=sim_dof_vel,
        sim_com_pos=sim_com_pos,
        foot_pos_l=foot_l,
        foot_pos_r=foot_r,
        torque_saturation_rate=float(sat_count / max(total_ctrl_elements, 1)),
        survived_steps=survived_steps,
        total_steps=t_len,
        fell_at_step=fell_at_step,
        preview_image_path=preview_path,
        video_path=vid_path,
    )


def _resize_to_height(frame: np.ndarray, target_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = float(target_h) / float(max(h, 1))
    new_w = max(2, int(round(w * scale)) // 2 * 2)
    return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)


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
    out.parent.mkdir(parents=True, exist_ok=True)

    writer: Optional[cv2.VideoWriter] = None
    src_idx = -1
    src_frame: Optional[np.ndarray] = None

    try:
        sim_idx = 0
        while True:
            ok_sim, sim_bgr = sim_cap.read()
            if not ok_sim:
                break

            target_src_idx = max(0, int(round((sim_idx / max(sim_fps, 1e-6)) * src_fps)))
            while src_idx < target_src_idx:
                ok_src, next_src = src_cap.read()
                if not ok_src:
                    break
                src_frame = next_src
                src_idx += 1

            left = src_frame if src_frame is not None else np.zeros_like(sim_bgr)
            left_rs = _resize_to_height(left, target_height)
            right_rs = _resize_to_height(sim_bgr, target_height)
            _draw_hud(left_rs, title_left, origin=(12, 28))
            _draw_hud(right_rs, title_right, origin=(12, 56))

            combined = np.hstack([left_rs, right_rs])
            if writer is None:
                ch, cw = combined.shape[:2]
                writer = cv2.VideoWriter(
                    str(out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    sim_fps,
                    (cw, ch),
                )
            writer.write(combined)
            sim_idx += 1
    finally:
        src_cap.release()
        sim_cap.release()
        if writer is not None:
            writer.release()

    if out.is_file():
        _transcode_h264(out)
    return out


def launch_interactive_viewer(
    traj: RobotTrajectoryData,
    mjcf_xml: str | Path,
    loop: bool = True,
    playback_speed: float = 1.0,
) -> None:
    """Launch an interactive MuJoCo 3D viewer to play back RobotTrajectoryData."""
    model = mj.MjModel.from_xml_path(str(mjcf_xml))
    data = mj.MjData(model)
    t_len = traj.root_pos.shape[0]
    n_dof = traj.dof_pos.shape[1]
    rr_wxyz = (
        traj.root_rot[:, [3, 0, 1, 2]] if traj.quat_order == "xyzw" else traj.root_rot
    )
    frame_dt = 1.0 / max(float(traj.fps) * float(playback_speed), 1e-3)

    with mj.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [float(traj.root_pos[0, 0]), float(traj.root_pos[0, 1]), 0.65]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 148.0
        viewer.cam.elevation = -14.0
        idx = 0
        while viewer.is_running():
            t0 = time.perf_counter()
            data.qpos[:3] = traj.root_pos[idx]
            data.qpos[3:7] = rr_wxyz[idx]
            data.qpos[7 : 7 + n_dof] = traj.dof_pos[idx]
            mj.mj_forward(model, data)
            viewer.sync()

            idx += 1
            if idx >= t_len:
                if loop:
                    idx = 0
                else:
                    break
            elapsed = time.perf_counter() - t0
            if elapsed < frame_dt:
                time.sleep(frame_dt - elapsed)
