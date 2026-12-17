"""MuJoCo kinematic playback, 500 Hz physics rollout, and interactive 3D viewer."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, List, Optional, Tuple

import cv2
import mujoco as mj
import mujoco.viewer
import numpy as np

from video_to_movement.common import (
    RobotTrajectoryData,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    require_joint_order,
)

from .video import draw_hud, open_video_writer, render_contact_sheet, transcode_h264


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
    sim_foot_contact: Optional[np.ndarray] = None  # (T, 2) binary physical floor contact
    preview_image_path: Optional[Path] = None
    video_path: Optional[Path] = None
    worst_self_collision_mm: float = 0.0


def _make_tracking_camera(lookat_xy: np.ndarray, distance: float) -> mj.MjvCamera:
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 148.0
    cam.elevation = -14.0
    cam.distance = float(distance)
    cam.lookat[:] = [float(lookat_xy[0]), float(lookat_xy[1]), 0.65]
    return cam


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
    n_dof = int(traj.dof_pos.shape[1])
    if n_dof > len(names):
        raise ValueError(f"Trajectory has {n_dof} joints, exceeding model's {len(names)} joints")
    require_joint_order(traj, names[:n_dof])
    return model


def _resolve_foot_body_ids(
    model: mj.MjModel,
    foot_bodies: Tuple[str, str],
) -> Tuple[int, int]:
    l_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, foot_bodies[0])
    r_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, foot_bodies[1])
    if l_bid < 0 or r_bid < 0:
        raise ValueError(
            f"Foot body names {foot_bodies!r} not found in MuJoCo model "
            f"(resolved ids: left={l_bid}, right={r_bid})."
        )
    return l_bid, r_bid


def _foot_subtree_collision_geoms(
    model: mj.MjModel,
    root_bid: int,
    floor_id: int,
) -> set[int]:
    """Collect all collision geoms on root_bid and its descendant bodies (e.g. ankle + toe)."""
    subtree = {int(root_bid)}
    for b in range(model.nbody):
        cur = b
        while cur > 0:
            if cur in subtree:
                subtree.add(b)
                break
            cur = int(model.body_parentid[cur])
    return {
        g
        for g in range(model.ngeom)
        if g != floor_id
        and int(model.geom_bodyid[g]) in subtree
        and (model.geom_contype[g] > 0 or model.geom_conaffinity[g] > 0)
    }


def _self_penetration(geom_bodyid: np.ndarray, data: mj.MjData) -> float:
    """Deepest robot-to-robot contact, excluding static world geometry (vectorized)."""
    ncon = int(data.ncon)
    if ncon <= 0:
        return 0.0
    dist = data.contact.dist[:ncon]
    if float(dist.min()) >= 0.0:
        return 0.0
    g1 = data.contact.geom1[:ncon]
    g2 = data.contact.geom2[:ncon]
    mask = (dist < 0.0) & (geom_bodyid[g1] > 0) & (geom_bodyid[g2] > 0)
    if not np.any(mask):
        return 0.0
    return float(-dist[mask].min())


def _detect_floor_foot_contacts(
    data: mj.MjData,
    floor_id: int,
    l_geoms: set[int],
    r_geoms: set[int],
    dist_tol_m: float = 0.002,
) -> Tuple[float, float]:
    """Read active MuJoCo floor contacts for left and right foot collision subtrees."""
    ncon = int(data.ncon)
    if floor_id < 0 or ncon <= 0:
        return 0.0, 0.0
    dist = data.contact.dist[:ncon]
    g1 = data.contact.geom1[:ncon]
    g2 = data.contact.geom2[:ncon]
    l_hit = False
    r_hit = False
    for ci in range(ncon):
        if dist[ci] > dist_tol_m:
            continue
        a = int(g1[ci])
        b = int(g2[ci])
        if a == floor_id:
            other = b
        elif b == floor_id:
            other = a
        else:
            continue
        if other in l_geoms:
            l_hit = True
        elif other in r_geoms:
            r_hit = True
        if l_hit and r_hit:
            break
    return (1.0 if l_hit else 0.0), (1.0 if r_hit else 0.0)


class _OffscreenCapture:
    """Shared offscreen MuJoCo renderer, preview sampler, and MP4 writer lifecycle."""

    def __init__(
        self,
        model: mj.MjModel,
        t_len: int,
        fps: float,
        output_dir: str | Path | None,
        artifact_prefix: str,
        hud_label: str,
        render_preview: bool,
        render_video: bool,
        camera_distance: float,
        render_size: Tuple[int, int],
        sample_ratios: Tuple[float, ...],
        transcode_to_h264: bool,
    ) -> None:
        self.fps = float(fps)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.artifact_prefix = artifact_prefix
        self.hud_label = hud_label
        self.render_preview = bool(render_preview)
        self.render_video = bool(render_video)
        self.camera_distance = float(camera_distance)
        self.transcode_to_h264 = bool(transcode_to_h264)
        self.sample_indices = (
            {
                min(t_len - 1, max(0, int(round(r * (t_len - 1)))))
                for r in sample_ratios
            }
            if t_len > 0
            else set()
        )
        self.sampled_frames: List[Tuple[int, float, np.ndarray]] = []
        self.renderer: Optional[mj.Renderer] = None
        self.writer: Optional[cv2.VideoWriter] = None
        self.video_path: Optional[Path] = None

        vid_w, vid_h = int(render_size[0]), int(render_size[1])
        if self.render_preview or self.render_video:
            model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), vid_w)
            model.vis.global_.offheight = max(int(model.vis.global_.offheight), vid_h)
            self.renderer = mj.Renderer(model, height=vid_h, width=vid_w)
        if self.render_video and self.output_dir is not None:
            self.video_path = self.output_dir / f"{artifact_prefix}.mp4"
            self.writer = open_video_writer(self.video_path, self.fps, (vid_w, vid_h))

    def capture(self, data: mj.MjData, frame_idx: int, lookat_xy: np.ndarray) -> None:
        if self.renderer is None or (not self.render_video and frame_idx not in self.sample_indices):
            return
        cam = _make_tracking_camera(lookat_xy, self.camera_distance)
        self.renderer.update_scene(data, camera=cam)
        rgb = self.renderer.render()
        t_s = frame_idx / self.fps
        if frame_idx in self.sample_indices:
            self.sampled_frames.append((frame_idx, t_s, rgb.copy()))
        if self.writer is not None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            draw_hud(bgr, f"{self.hud_label} t={t_s:.2f}s")
            self.writer.write(bgr)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def finalize(self) -> Tuple[Optional[Path], Optional[Path]]:
        if self.video_path is not None and self.transcode_to_h264:
            transcode_h264(self.video_path)
        preview_path: Optional[Path] = None
        if self.render_preview and self.sampled_frames and self.output_dir is not None:
            preview_path = render_contact_sheet(
                self.sampled_frames,
                self.output_dir / f"{self.artifact_prefix}_preview.jpg",
                self.hud_label,
            )
        return preview_path, self.video_path


def run_kinematic_playback(
    traj: RobotTrajectoryData,
    mjcf_xml: str | Path,
    output_dir: str | Path | None = None,
    render_preview: bool = True,
    render_video: bool = False,
    camera_distance: float = 2.0,
    render_size: Tuple[int, int] = (640, 480),
    *,
    artifact_prefix: str = "sim_kinematic",
    hud_label: str = "Kinematic",
    foot_bodies: Tuple[str, str] = ("leg_l6_link", "leg_r6_link"),
    transcode_h264: bool = True,
) -> SimulationResult:
    """Replay RobotTrajectoryData kinematically in MuJoCo to extract CoM, feet, and renders."""
    model = _load_playback_model(mjcf_xml, traj)
    data = mj.MjData(model)
    l_foot_bid, r_foot_bid = _resolve_foot_body_ids(model, foot_bodies)
    floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    l_foot_geoms = _foot_subtree_collision_geoms(model, l_foot_bid, floor_id)
    r_foot_geoms = _foot_subtree_collision_geoms(model, r_foot_bid, floor_id)

    t_len = traj.root_pos.shape[0]
    if t_len < 1:
        raise ValueError("Trajectory must have at least one frame")
    n_dof = traj.dof_pos.shape[1]
    com_pos = np.zeros((t_len, 3), dtype=np.float64)
    foot_l = np.zeros((t_len, 3), dtype=np.float64)
    foot_r = np.zeros((t_len, 3), dtype=np.float64)
    sim_foot_contact = np.zeros((t_len, 2), dtype=np.float32) if floor_id >= 0 else None

    rr_wxyz = (
        quat_xyzw_to_wxyz(traj.root_rot) if traj.quat_order == "xyzw" else traj.root_rot
    )
    capture = _OffscreenCapture(
        model=model,
        t_len=t_len,
        fps=traj.fps,
        output_dir=output_dir,
        artifact_prefix=artifact_prefix,
        hud_label=hud_label,
        render_preview=render_preview,
        render_video=render_video,
        camera_distance=camera_distance,
        render_size=render_size,
        sample_ratios=(0.10, 0.28, 0.46, 0.64, 0.82, 0.96),
        transcode_to_h264=transcode_h264,
    )
    try:
        for t in range(t_len):
            data.qpos[:3] = traj.root_pos[t]
            data.qpos[3:7] = rr_wxyz[t]
            data.qpos[7 : 7 + n_dof] = traj.dof_pos[t]
            mj.mj_forward(model, data)

            com_pos[t] = data.subtree_com[0].copy()
            foot_l[t] = data.xpos[l_foot_bid].copy()
            foot_r[t] = data.xpos[r_foot_bid].copy()
            if sim_foot_contact is not None:
                sim_foot_contact[t] = _detect_floor_foot_contacts(
                    data, floor_id, l_foot_geoms, r_foot_geoms
                )
            capture.capture(data, t, traj.root_pos[t, :2])
    finally:
        capture.close()

    preview_path, vid_path = capture.finalize()
    if traj.dof_vel is not None:
        sim_dof_vel = traj.dof_vel.copy()
    elif t_len >= 2:
        sim_dof_vel = np.gradient(traj.dof_pos, 1.0 / float(traj.fps), axis=0)
    else:
        sim_dof_vel = np.zeros_like(traj.dof_pos)

    return SimulationResult(
        mode="kinematic",
        fps=float(traj.fps),
        sim_root_pos=traj.root_pos.copy(),
        sim_root_rot_xyzw=(
            traj.root_rot.copy()
            if traj.quat_order == "xyzw"
            else quat_wxyz_to_xyzw(traj.root_rot)
        ),
        sim_dof_pos=traj.dof_pos.copy(),
        sim_dof_vel=sim_dof_vel,
        sim_com_pos=com_pos,
        foot_pos_l=foot_l,
        foot_pos_r=foot_r,
        torque_saturation_rate=0.0,
        survived_steps=t_len,
        total_steps=t_len,
        fell_at_step=None,
        sim_foot_contact=sim_foot_contact,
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
    foot_bodies: Tuple[str, str] = ("leg_l6_link", "leg_r6_link"),
    passive_joint_pd: Tuple[float, float, float] = (15.0, 1.5, 12.0),
    transcode_h264: bool = True,
    observe_joints: Callable[[np.ndarray, np.ndarray, float], None] | None = None,
) -> SimulationResult:
    """Track a reference. observe_joints receives borrowed (q, qd, dt) batches at physics rate,
    including t=0 and only intervals ending in a survived frame.
    """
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
    l_foot_bid, r_foot_bid = _resolve_foot_body_ids(model, foot_bodies)
    floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    l_foot_geoms = _foot_subtree_collision_geoms(model, l_foot_bid, floor_id)
    r_foot_geoms = _foot_subtree_collision_geoms(model, r_foot_bid, floor_id)

    t_len = traj.root_pos.shape[0]
    if t_len < 1:
        raise ValueError("Trajectory must have at least one frame")
    n_dof = traj.dof_pos.shape[1]
    ref_dt = 1.0 / float(traj.fps)
    sim_steps_per_ref = ref_dt / sim_dt
    samples = (
        np.empty((int(np.ceil(sim_steps_per_ref)) + 1, 2, n_dof))
        if observe_joints is not None else None
    )
    sim_steps_per_control = control_dt / sim_dt
    eff_policy_dt = ref_dt if policy_dt is None else float(policy_dt)
    sim_steps_per_policy = eff_policy_dt / sim_dt

    rr_wxyz = (
        quat_xyzw_to_wxyz(traj.root_rot) if traj.quat_order == "xyzw" else traj.root_rot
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
        extra_q = np.zeros(max(0, model.nq - (7 + n_dof)), dtype=np.float64)
        q0 = np.concatenate((traj.root_pos[0], rr_wxyz[0], traj.dof_pos[0], extra_q))
        q1 = np.concatenate((traj.root_pos[1], rr_wxyz[1], traj.dof_pos[1], extra_q))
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
    sim_foot_contact = np.zeros((t_len, 2), dtype=np.float32) if floor_id >= 0 else None

    label = hud_label or ("Physics RL" if mode == "physics_rl" else "Physics PD")
    capture = _OffscreenCapture(
        model=model,
        t_len=t_len,
        fps=traj.fps,
        output_dir=output_dir,
        artifact_prefix=artifact_prefix,
        hud_label=label,
        render_preview=render_preview,
        render_video=render_video,
        camera_distance=camera_distance,
        render_size=render_size,
        sample_ratios=(0.05, 0.15, 0.30, 0.50, 0.75, 0.95),
        transcode_to_h264=transcode_h264,
    )

    sat_count = 0
    total_ctrl_elements = 0
    fell_at_step: Optional[int] = None
    survived_steps = 0
    physics_step = 0
    control_updates = 0
    next_control_step = 0
    policy_updates = 0
    next_policy_step = 0

    def _record_frame(frame_idx: int) -> None:
        nonlocal fell_at_step, survived_steps
        sim_root_pos[frame_idx] = data.qpos[:3].copy()
        sim_root_rot[frame_idx] = data.qpos[[4, 5, 6, 3]].copy()
        sim_dof_pos[frame_idx] = data.qpos[7 : 7 + n_dof].copy()
        sim_dof_vel[frame_idx] = data.qvel[6 : 6 + n_dof].copy()
        sim_com_pos[frame_idx] = data.subtree_com[0].copy()
        foot_l[frame_idx] = data.xpos[l_foot_bid].copy()
        foot_r[frame_idx] = data.xpos[r_foot_bid].copy()
        if sim_foot_contact is not None:
            sim_foot_contact[frame_idx] = _detect_floor_foot_contacts(
                data, floor_id, l_foot_geoms, r_foot_geoms
            )

        tilt = _base_tilt_rad(data.qpos[3:7])
        if fell_at_step is None:
            if data.qpos[2] < fall_min_base_height_m or tilt > fall_max_roll_pitch_rad:
                fell_at_step = frame_idx
            else:
                survived_steps += 1
        capture.capture(data, frame_idx, data.qpos[:2])

    geom_bodyid = np.asarray(model.geom_bodyid, dtype=np.int32)
    try:
        # Frame 0 records the exact initial state at t=0 before stepping [0, dt_ref].
        _record_frame(0)
        if survived_steps and observe_joints is not None:
            observe_joints(sim_dof_pos[:1], sim_dof_vel[:1], sim_dt)
        worst_depth = _self_penetration(geom_bodyid, data) if survived_steps else 0.0
        for t in range(t_len - 1):
            q_des = traj.dof_pos[t + 1]
            qd_des = qd_ref[t + 1]
            interval_sat = 0
            interval_ctrl = 0
            interval_depth = 0.0
            start_step = physics_step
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
                    n_ctrl = len(ctrl)
                    data.ctrl[:n_ctrl] = ctrl
                    if n_ctrl < model.nu:
                        p_kp, p_kd, p_lim = passive_joint_pd
                        for extra_idx in range(n_ctrl, model.nu):
                            q_e = float(data.qpos[7 + extra_idx]) if (7 + extra_idx) < model.nq else 0.0
                            v_e = float(data.qvel[6 + extra_idx]) if (6 + extra_idx) < model.nv else 0.0
                            val = -p_kp * q_e - p_kd * v_e
                            if val > p_lim:
                                val = p_lim
                            elif val < -p_lim:
                                val = -p_lim
                            data.ctrl[extra_idx] = val
                    interval_sat += int(sat.sum())
                    interval_ctrl += int(sat.size)
                    control_updates += 1
                    next_control_step = round(control_updates * sim_steps_per_control)
                mj.mj_step(model, data)
                physics_step += 1
                # mj_step leaves contacts at the start of this substep.
                if fell_at_step is None:
                    d_pen = _self_penetration(geom_bodyid, data)
                    if d_pen > interval_depth:
                        interval_depth = d_pen
                    if samples is not None:
                        sample = samples[physics_step - start_step - 1]
                        sample[0] = data.qpos[7 : 7 + n_dof]
                        sample[1] = data.qvel[6 : 6 + n_dof]

            # Align contacts, foot positions and CoM with the integrated qpos.
            mj.mj_fwdPosition(model, data)
            _record_frame(t + 1)
            # Only accumulate torque saturation over survived intervals (exclude post-fall steps).
            if fell_at_step is None:
                if samples is not None and observe_joints is not None and physics_step > start_step:
                    batch = samples[:physics_step - start_step]
                    observe_joints(batch[:, 0], batch[:, 1], sim_dt)
                worst_depth = max(worst_depth, interval_depth, _self_penetration(geom_bodyid, data))
                sat_count += interval_sat
                total_ctrl_elements += interval_ctrl
    finally:
        capture.close()

    preview_path, vid_path = capture.finalize()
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
        worst_self_collision_mm=1000.0 * worst_depth,
        sim_foot_contact=sim_foot_contact,
        preview_image_path=preview_path,
        video_path=vid_path,
    )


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
    if t_len < 1:
        raise ValueError("Cannot launch viewer on an empty trajectory")
    n_dof = traj.dof_pos.shape[1]
    rr_wxyz = (
        quat_xyzw_to_wxyz(traj.root_rot) if traj.quat_order == "xyzw" else traj.root_rot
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
