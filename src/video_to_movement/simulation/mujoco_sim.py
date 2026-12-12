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

from video_to_movement.common import HumanMotionData, RobotTrajectoryData, fit_frame, require_joint_order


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


def _load_playback_model(mjcf_xml: str | Path, traj: RobotTrajectoryData) -> mj.MjModel:
    model = mj.MjModel.from_xml_path(str(mjcf_xml))
    if (
        model.njnt == 0
        or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
        or model.nq != 7 + model.njnt - 1
    ):
        raise ValueError("Playback requires a floating base followed by one-DoF joints")
    names = [
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, joint_id)
        for joint_id in range(1, model.njnt)
    ]
    require_joint_order(traj, names)
    return model


def run_kinematic_playback(
    traj: RobotTrajectoryData,
    mjcf_xml: str | Path,
    output_dir: str | Path | None = None,
    render_preview: bool = True,
    render_video: bool = False,
    camera_distance: float = 2.0,
    render_size: Tuple[int, int] = (640, 480),
    *,
    hud_label: str = "Kinematic",
) -> SimulationResult:
    """Replay RobotTrajectoryData kinematically in MuJoCo to extract CoM, feet, and renders."""
    model = _load_playback_model(mjcf_xml, traj)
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
                    _draw_hud(bgr, f"{hud_label} t={t / traj.fps:.2f}s")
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
            hud_label,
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
    compute_ctrl_fn: Optional[
        Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]
    ] = None,
    sim_dt: float = 0.002,
    fall_min_base_height_m: float = 0.45,
    fall_max_roll_pitch_rad: float = 0.70,
    output_dir: str | Path | None = None,
    render_preview: bool = True,
    render_video: bool = False,
    camera_distance: float = 2.0,
    render_size: Tuple[int, int] = (640, 480),
    *,
    control_dt: float | None = None,
    state_ctrl_fn: Optional[
        Callable[[np.ndarray, np.ndarray, int, bool], Tuple[np.ndarray, np.ndarray]]
    ] = None,
    policy_dt: float | None = None,
    mode: str = "physics_pd",
    artifact_prefix: str = "sim_physics",
    hud_label: str | None = None,
    init_qvel_from_traj: bool = False,
) -> SimulationResult:
    """Track trajectory samples with periodic PD or closed-loop whole-body RL control."""
    if compute_ctrl_fn is None and state_ctrl_fn is None:
        raise ValueError("Provide either compute_ctrl_fn or state_ctrl_fn")
    control_dt = sim_dt if control_dt is None else control_dt
    if not np.isfinite(sim_dt) or sim_dt <= 0.0:
        raise ValueError("sim_dt must be finite and positive")
    if not np.isfinite(control_dt) or control_dt < sim_dt:
        raise ValueError("control_dt must be finite and at least sim_dt")
    if not np.isfinite(traj.fps) or traj.fps <= 0.0:
        raise ValueError("trajectory fps must be finite and positive")
    if policy_dt is not None and (not np.isfinite(policy_dt) or policy_dt < control_dt):
        raise ValueError("policy_dt must be finite and at least control_dt")

    model = _load_playback_model(mjcf_xml, traj)
    model.opt.timestep = float(sim_dt)
    data = mj.MjData(model)

    l_foot_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "leg_l6_link")
    r_foot_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "leg_r6_link")

    t_len = traj.root_pos.shape[0]
    n_dof = traj.dof_pos.shape[1]
    ref_dt = 1.0 / float(traj.fps)
    sim_steps_per_ref = ref_dt / sim_dt
    sim_steps_per_control = control_dt / sim_dt
    eff_policy_dt = ref_dt if policy_dt is None else float(policy_dt)
    sim_steps_per_policy = eff_policy_dt / sim_dt

    rr_wxyz = (
        traj.root_rot[:, [3, 0, 1, 2]] if traj.quat_order == "xyzw" else traj.root_rot
    )
    qd_ref = traj.dof_vel
    if qd_ref is None:
        qd_ref = np.gradient(traj.dof_pos, ref_dt, axis=0) if t_len > 1 else np.zeros_like(traj.dof_pos)

    # Initialize robot cleanly at frame 0 pose (and optional reference velocity)
    data.qpos[:3] = traj.root_pos[0]
    data.qpos[3:7] = rr_wxyz[0]
    data.qpos[7 : 7 + n_dof] = traj.dof_pos[0]
    data.qvel[:] = 0.0
    if init_qvel_from_traj and t_len > 1:
        q0 = np.concatenate((traj.root_pos[0], rr_wxyz[0], traj.dof_pos[0]))
        q1 = np.concatenate((traj.root_pos[1], rr_wxyz[1], traj.dof_pos[1]))
        mj.mj_differentiatePos(model, data.qvel, ref_dt, q0, q1)
        if traj.dof_vel is not None:
            data.qvel[6 : 6 + n_dof] = traj.dof_vel[0]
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
    label = hud_label or ("Physics RL" if mode == "physics_rl" else "Physics PD")
    if render_video and output_dir is not None:
        vid_path = Path(output_dir) / f"{artifact_prefix}.mp4"
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), traj.fps, (vid_w, vid_h))

    sat_count = 0
    total_ctrl_elements = 0
    fell_at_step: Optional[int] = None
    survived_steps = 0
    physics_step = 0
    control_updates = 0
    next_control_step = 0
    policy_updates = 0
    next_policy_step = 0

    try:
        for t in range(t_len):
            q_des = traj.dof_pos[t]
            qd_des = qd_ref[t]
            # Schedule against cumulative time so noninteger periods do not drift.
            frame_end_step = round((t + 1) * sim_steps_per_ref)
            while physics_step < frame_end_step:
                if physics_step == next_control_step:
                    if state_ctrl_fn is not None:
                        update_policy = physics_step >= next_policy_step
                        ctrl, sat = state_ctrl_fn(
                            data.qpos,
                            data.qvel,
                            t,
                            update_policy,
                        )
                        if update_policy:
                            policy_updates += 1
                            next_policy_step = round(policy_updates * sim_steps_per_policy)
                    else:
                        assert compute_ctrl_fn is not None
                        ctrl, sat = compute_ctrl_fn(
                            data.qpos[7 : 7 + n_dof],
                            data.qvel[6 : 6 + n_dof],
                            q_des,
                            qd_des,
                        )
                    data.ctrl[:] = ctrl
                    sat_count += int(np.sum(sat))
                    total_ctrl_elements += int(sat.size)
                    control_updates += 1
                    next_control_step = round(control_updates * sim_steps_per_control)
                mj.mj_step(model, data)
                physics_step += 1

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
                    _draw_hud(bgr, f"{label} t={t / traj.fps:.2f}s")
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
            Path(output_dir) / f"{artifact_prefix}_preview.jpg",
            label,
        )

    return SimulationResult(
        mode=mode,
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


def _source_panel_size(height: int) -> tuple[int, int]:
    return max(2, round(height * 16 / 9) // 2 * 2), height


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
    source_size = _source_panel_size(target_height)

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
            left_rs = fit_frame(left, source_size)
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


_SMPL24_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20), (20, 22),
    (9, 14), (14, 17), (17, 19), (19, 21), (21, 23),
)
_LEFT_CHAINS = {1, 4, 7, 13, 16, 18, 20}
_RIGHT_CHAINS = {2, 5, 8, 14, 17, 19, 21}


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
    """Render 3D Z-up human skeleton from MuJoCo-matched camera with floor grid."""
    w, h = int(panel_wh[0]), int(panel_wh[1])
    panel = np.full((h, w, 3), 30, dtype=np.uint8)
    cx, cy = float(joints_3d[0, 0]), float(joints_3d[0, 1])
    lookat = np.array([cx, cy, 0.85], dtype=np.float64)

    # Subtle z=0 perspective ground grid
    grid_vals = np.linspace(-1.2, 1.2, 7)
    for g in grid_vals:
        line_x = np.array([[cx - 1.2, cy + g, 0.0], [cx + 1.2, cy + g, 0.0]])
        uv_x, _ = _project_points_3d(line_x, lookat, w, h)
        p1, p2 = tuple(np.round(uv_x[0]).astype(int)), tuple(np.round(uv_x[1]).astype(int))
        cv2.line(panel, p1, p2, (58, 62, 66), 1, cv2.LINE_AA)

        line_y = np.array([[cx + g, cy - 1.2, 0.0], [cx + g, cy + 1.2, 0.0]])
        uv_y, _ = _project_points_3d(line_y, lookat, w, h)
        q1, q2 = tuple(np.round(uv_y[0]).astype(int)), tuple(np.round(uv_y[1]).astype(int))
        cv2.line(panel, q1, q2, (58, 62, 66), 1, cv2.LINE_AA)

    uv, _ = _project_points_3d(joints_3d, lookat, w, h)
    px = np.round(uv).astype(int)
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

    _draw_hud(panel, f"{title} t={t_s:.2f}s", origin=(12, 28))
    return panel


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
    if human_motion.keypoints_3d is None:
        raise ValueError("HumanMotionData.keypoints_3d is required for 3-panel comparison.")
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

            t_s = sim_idx / max(sim_fps, 1e-6)
            target_src_idx = max(0, int(round(t_s * src_fps)))
            while src_idx < target_src_idx:
                ok_src, next_src = src_cap.read()
                if not ok_src:
                    break
                src_frame = next_src
                src_idx += 1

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
            _draw_hud(left_rs, title_left, origin=(12, 28))
            _draw_hud(right_rs, title_right, origin=(12, 56))

            combined = np.hstack([left_rs, mid_rs, right_rs])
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


def _make_placeholder_panel(panel_wh: Tuple[int, int], title: str, message: str) -> np.ndarray:
    w, h = int(panel_wh[0]), int(panel_wh[1])
    panel = np.full((h, w, 3), 28, dtype=np.uint8)
    _draw_hud(panel, title, origin=(12, 28))
    _draw_hud(panel, message, origin=(max(12, w // 2 - 120), h // 2))
    return panel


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
    out.parent.mkdir(parents=True, exist_ok=True)
    writer: Optional[cv2.VideoWriter] = None
    src_idx = -1
    src_frame: Optional[np.ndarray] = None
    last_rl_frame: Optional[np.ndarray] = None

    try:
        frame_idx = 0
        while True:
            ok_kin, kin_bgr = kin_cap.read()
            if not ok_kin:
                break
            t_s = frame_idx / max(sim_fps, 1e-6)

            # Top-left: source human RGB video
            if src_cap is not None:
                target_src_idx = max(0, int(round(t_s * src_fps)))
                while src_idx < target_src_idx:
                    ok_src, next_src = src_cap.read()
                    if not ok_src:
                        break
                    src_frame = next_src
                    src_idx += 1
                if src_frame is not None:
                    tl = fit_frame(src_frame, p_wh)
                    _draw_hud(tl, f"{titles[0]} t={t_s:.2f}s", origin=(12, 28))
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

            # Bottom-right: closed-loop RL physics rollout
            if rl_cap is not None:
                ok_rl, rl_bgr = rl_cap.read()
                if ok_rl:
                    last_rl_frame = rl_bgr
                if last_rl_frame is not None:
                    br = fit_frame(last_rl_frame, p_wh)
                else:
                    br = _make_placeholder_panel(p_wh, titles[3], "No RL frame")
            else:
                br = _make_placeholder_panel(p_wh, titles[3], "RL Skipped")

            top = np.hstack([tl, tr])
            bottom = np.hstack([bl, br])
            grid = np.vstack([top, bottom])
            # Clean 2px divider crosshair separating the four panels
            grid[ph - 1 : ph + 1, :] = (70, 70, 70)
            grid[:, pw - 1 : pw + 1] = (70, 70, 70)

            if writer is None:
                gh, gw = grid.shape[:2]
                writer = cv2.VideoWriter(
                    str(out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    sim_fps,
                    (gw, gh),
                )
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
        _transcode_h264(out)
    return out


def launch_interactive_viewer(
    traj: RobotTrajectoryData,
    mjcf_xml: str | Path,
    loop: bool = True,
    playback_speed: float = 1.0,
) -> None:
    """Launch an interactive MuJoCo 3D viewer to play back RobotTrajectoryData."""
    model = _load_playback_model(mjcf_xml, traj)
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
