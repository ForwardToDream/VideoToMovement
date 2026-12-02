"""Adaptive rhythm-preserving B-spline, quintic, and Savitzky-Golay trajectory optimizers."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from video_to_movement.common.schemas import RobotTrajectoryData

from .config import RobotLimits, TrajectoryOptConfig


def resample_trajectory(
    traj: RobotTrajectoryData,
    target_fps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Resample root_pos, root_rot (xyzw), dof_pos, foot_contact, com_pos to target_fps."""
    t_in_len = traj.root_pos.shape[0]
    t_in = np.arange(t_in_len, dtype=np.float64) / float(traj.fps)
    duration = t_in[-1]
    if t_in_len < 2 or abs(traj.fps - target_fps) < 1e-6:
        return (
            traj.root_pos.astype(np.float64).copy(),
            traj.root_rot.astype(np.float64).copy(),
            traj.dof_pos.astype(np.float64).copy(),
            traj.foot_contact.copy() if traj.foot_contact is not None else None,
            traj.com_pos.astype(np.float64).copy() if traj.com_pos is not None else None,
            t_in,
        )

    n_out = max(2, int(round(duration * target_fps)) + 1)
    t_out = np.linspace(0.0, duration, n_out, dtype=np.float64)

    root_pos = CubicSpline(t_in, traj.root_pos.astype(np.float64), axis=0)(t_out)
    dof_pos = CubicSpline(t_in, traj.dof_pos.astype(np.float64), axis=0)(t_out)

    q_in = traj.root_rot.astype(np.float64).copy()
    if traj.quat_order == "wxyz":
        q_in = q_in[:, [1, 2, 3, 0]]
    for i in range(1, q_in.shape[0]):
        if np.dot(q_in[i], q_in[i - 1]) < 0.0:
            q_in[i] = -q_in[i]
    root_rot = Slerp(t_in, R.from_quat(q_in))(t_out).as_quat()
    for i in range(1, root_rot.shape[0]):
        if np.dot(root_rot[i], root_rot[i - 1]) < 0.0:
            root_rot[i] = -root_rot[i]

    fc_out = None
    if traj.foot_contact is not None:
        idx_nn = np.clip(np.rint(t_out * traj.fps).astype(int), 0, t_in_len - 1)
        fc_out = traj.foot_contact[idx_nn].copy()

    com_out = None
    if traj.com_pos is not None:
        com_out = CubicSpline(t_in, traj.com_pos.astype(np.float64), axis=0)(t_out)

    return root_pos, root_rot, dof_pos, fc_out, com_out, t_out


def detect_dance_keyframes(
    dof_pos: np.ndarray,
    fps: float,
    joint_names: list[str],
    cfg: TrajectoryOptConfig,
) -> np.ndarray:
    """Return boolean mask (T,) marking rhythmic accents / high-expressiveness windows."""
    t_len = dof_pos.shape[0]
    mask = np.zeros(t_len, dtype=bool)
    if t_len < 5 or not cfg.adaptive_enabled:
        return mask

    feat_idx = [i for i, n in enumerate(joint_names) if n in set(cfg.feature_joints)]
    if not feat_idx:
        feat_idx = list(range(dof_pos.shape[1]))

    vel = np.gradient(dof_pos[:, feat_idx], 1.0 / fps, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    thr = float(np.percentile(speed, cfg.velocity_peak_percentile))

    win = max(1, int(round(cfg.keyframe_window_s * fps)))
    for t in range(1, t_len - 1):
        if speed[t] >= thr and speed[t] >= speed[t - 1] and speed[t] >= speed[t + 1]:
            lo = max(0, t - win)
            hi = min(t_len, t + win + 1)
            mask[lo:hi] = True
    mask[0] = True
    mask[-1] = True
    return mask


def _diff_matrix(n: int, order: int, dt: float) -> np.ndarray:
    mat = np.eye(n, dtype=np.float64)
    for _ in range(order):
        mat = np.diff(mat, axis=0) / dt
    return mat


def _solve_adaptive_bspline(
    t: np.ndarray,
    y_ref: np.ndarray,
    track_weights: np.ndarray,
    jerk_weights: np.ndarray,
    w_acc: float,
    w_jerk: float,
    degree: int,
    knot_interval_s: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a C^(k-2) B-spline minimizing tracking error + weighted acceleration & jerk."""
    n_samples = t.shape[0]
    if n_samples <= degree + 2:
        vel = np.gradient(y_ref, t, axis=0)
        acc = np.gradient(vel, t, axis=0)
        return y_ref.copy(), vel, acc

    dt = float(np.mean(np.diff(t)))
    duration = t[-1] - t[0]
    n_internal = max(2, int(round(duration / max(knot_interval_s, dt))) - 1)
    internal = np.linspace(t[0], t[-1], n_internal + 2)[1:-1]
    knots = np.concatenate(
        [np.repeat(t[0], degree + 1), internal, np.repeat(t[-1], degree + 1)]
    )

    B = BSpline.design_matrix(t, knots, degree).toarray()
    D2 = _diff_matrix(n_samples, 2, dt) @ B
    D3 = _diff_matrix(n_samples, 3, dt) @ B

    # Scale regularization so weights remain invariant to dt magnitude
    w_t = track_weights[:, None]
    w_j = jerk_weights[: D3.shape[0], None]
    lhs = (
        B.T @ (w_t * B)
        + (w_acc * (dt ** 3)) * (D2.T @ D2)
        + (w_jerk * (dt ** 5)) * (D3.T @ (w_j * D3))
        + 1e-8 * np.eye(B.shape[1])
    )
    rhs = B.T @ (w_t * y_ref)
    coeffs = np.linalg.solve(lhs, rhs)

    spline = BSpline(knots, coeffs, degree)
    pos = spline(t)
    vel = spline.derivative(1)(t)
    acc = spline.derivative(2)(t)
    return pos, vel, acc


def _smooth_quintic_segments(
    t: np.ndarray, y_ref: np.ndarray, segment_s: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise C2 quintic polynomial interpolation through sampled waypoints."""
    n = t.shape[0]
    if n < 6:
        vel = np.gradient(y_ref, t, axis=0)
        acc = np.gradient(vel, t, axis=0)
        return y_ref.copy(), vel, acc
    dt = float(np.mean(np.diff(t)))
    stride = max(2, int(round(segment_s / dt)))
    idx = np.unique(np.append(np.arange(0, n, stride), n - 1))
    if idx.size < 4:
        idx = np.linspace(0, n - 1, min(n, 4), dtype=int)

    t_wp = t[idx]
    y_wp = y_ref[idx]
    v_est = np.gradient(y_ref, dt, axis=0)[idx]
    a_est = np.gradient(np.gradient(y_ref, dt, axis=0), dt, axis=0)[idx]

    pos = np.zeros_like(y_ref)
    vel = np.zeros_like(y_ref)
    acc = np.zeros_like(y_ref)
    for s in range(len(idx) - 1):
        i0, i1 = idx[s], idx[s + 1]
        T = t_wp[s + 1] - t_wp[s]
        p0, p1 = y_wp[s], y_wp[s + 1]
        v0, v1 = v_est[s], v_est[s + 1]
        a0, a1 = a_est[s], a_est[s + 1]
        c0 = p0
        c1 = v0
        c2 = 0.5 * a0
        A = np.array(
            [
                [T ** 3, T ** 4, T ** 5],
                [3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
                [6 * T, 12 * T ** 2, 20 * T ** 3],
            ]
        )
        b = np.stack(
            [
                p1 - (c0 + c1 * T + c2 * T ** 2),
                v1 - (c1 + 2 * c2 * T),
                a1 - 2 * c2,
            ],
            axis=0,
        )
        c345 = np.linalg.solve(A, b)
        tau = (t[i0 : i1 + 1] - t_wp[s])[:, None]
        pos[i0 : i1 + 1] = c0 + c1 * tau + c2 * tau ** 2 + c345[0] * tau ** 3 + c345[1] * tau ** 4 + c345[2] * tau ** 5
        vel[i0 : i1 + 1] = c1 + 2 * c2 * tau + 3 * c345[0] * tau ** 2 + 4 * c345[1] * tau ** 3 + 5 * c345[2] * tau ** 4
        acc[i0 : i1 + 1] = 2 * c2 + 6 * c345[0] * tau + 12 * c345[1] * tau ** 2 + 20 * c345[2] * tau ** 3
    return pos, vel, acc


def _clamp_kinematic_limits(
    pos: np.ndarray,
    dt: float,
    pos_min: np.ndarray,
    pos_max: np.ndarray,
    vel_max: np.ndarray,
    enforce_vel: bool,
) -> np.ndarray:
    """Project trajectory strictly inside joint position & step-velocity limits."""
    out = np.clip(pos, pos_min[None, :], pos_max[None, :])
    if enforce_vel and out.shape[0] > 1:
        max_step = vel_max[None, :] * dt
        for t in range(1, out.shape[0]):
            delta = np.clip(out[t] - out[t - 1], -max_step[0], max_step[0])
            out[t] = np.clip(out[t - 1] + delta, pos_min, pos_max)
    return out


def optimize_robot_trajectory(
    traj: RobotTrajectoryData,
    limits: RobotLimits,
    cfg: TrajectoryOptConfig,
) -> RobotTrajectoryData:
    """Resample, smooth with adaptive rhythm preservation, and enforce joint limits."""
    root_pos_r, root_rot_r, dof_r, fc_r, com_r, t = resample_trajectory(
        traj, target_fps=cfg.output_fps
    )
    t_len = t.shape[0]
    dt = 1.0 / cfg.output_fps

    # Compute raw jerk before optimization for evaluation metadata
    raw_jerk = np.diff(dof_r, n=3, axis=0) / (dt ** 3) if t_len > 4 else np.zeros((1, dof_r.shape[1]))
    raw_msj = float(np.mean(raw_jerk ** 2))

    joint_names = traj.joint_names or limits.joint_names
    keyframes = detect_dance_keyframes(dof_r, cfg.output_fps, joint_names, cfg)

    track_w = np.ones(t_len, dtype=np.float64)
    track_w[keyframes] = cfg.keyframe_locking_weight
    jerk_w = np.full(t_len, cfg.jerk_scale_idle, dtype=np.float64)
    jerk_w[keyframes] = cfg.jerk_scale_keyframe

    if cfg.method == "savgol":
        win = min(cfg.savgol_window_length, t_len if t_len % 2 == 1 else t_len - 1)
        if win >= cfg.savgol_polyorder + 2:
            dof_opt = savgol_filter(dof_r, window_length=win, polyorder=cfg.savgol_polyorder, axis=0)
            root_opt = savgol_filter(root_pos_r, window_length=win, polyorder=cfg.savgol_polyorder, axis=0)
        else:
            dof_opt, root_opt = dof_r.copy(), root_pos_r.copy()
        dof_vel = np.gradient(dof_opt, dt, axis=0)
        dof_acc = np.gradient(dof_vel, dt, axis=0)
    elif cfg.method == "quintic_poly":
        dof_opt, dof_vel, dof_acc = _smooth_quintic_segments(t, dof_r, cfg.quintic_segment_s)
        root_opt, _, _ = _smooth_quintic_segments(t, root_pos_r, cfg.quintic_segment_s)
    else:
        # Per-group tracking scaling combined with adaptive beat-aware jerk penalties
        dof_opt = np.zeros_like(dof_r)
        dof_vel = np.zeros_like(dof_r)
        dof_acc = np.zeros_like(dof_r)
        for g in sorted(set(limits.groups)):
            cols = [i for i, grp in enumerate(limits.groups) if grp == g]
            gw = cfg.group_weights.get(g, 1.0)
            p_g, v_g, a_g = _solve_adaptive_bspline(
                t=t,
                y_ref=dof_r[:, cols],
                track_weights=track_w * gw,
                jerk_weights=jerk_w,
                w_acc=cfg.weight_acc,
                w_jerk=cfg.weight_jerk,
                degree=cfg.bspline_degree,
                knot_interval_s=cfg.knot_interval_s,
            )
            dof_opt[:, cols] = p_g
            dof_vel[:, cols] = v_g
            dof_acc[:, cols] = a_g

        rw = cfg.group_weights.get("root_pos", 2.0)
        root_opt, _, _ = _solve_adaptive_bspline(
            t=t,
            y_ref=root_pos_r,
            track_weights=track_w * rw,
            jerk_weights=jerk_w,
            w_acc=cfg.weight_acc,
            w_jerk=cfg.weight_jerk,
            degree=cfg.bspline_degree,
            knot_interval_s=cfg.knot_interval_s,
        )

    # Enforce hard joint position margins & velocity limits, then refresh derivatives
    margin = np.minimum(
        cfg.joint_limit_margin_rad,
        0.1 * (limits.pos_max - limits.pos_min),
    )
    pos_lo = limits.pos_min + margin
    pos_hi = limits.pos_max - margin
    dof_clamped = _clamp_kinematic_limits(
        dof_opt,
        dt=dt,
        pos_min=pos_lo,
        pos_max=pos_hi,
        vel_max=limits.vel_max,
        enforce_vel=cfg.enforce_velocity_limits,
    )
    if not np.allclose(dof_clamped, dof_opt, atol=1e-6):
        dof_opt = dof_clamped
        dof_vel = np.gradient(dof_opt, dt, axis=0)
        dof_acc = np.gradient(dof_vel, dt, axis=0)

    # Sanity bound for stationary dance root XY excursion
    xy_norm = np.linalg.norm(root_opt[:, :2], axis=1)
    over = xy_norm > cfg.inplace_root_xy_bound_m
    if np.any(over):
        root_opt[over, :2] *= (cfg.inplace_root_xy_bound_m / xy_norm[over])[:, None]

    opt_jerk = np.diff(dof_opt, n=3, axis=0) / (dt ** 3) if t_len > 4 else np.zeros((1, dof_opt.shape[1]))
    opt_msj = float(np.mean(opt_jerk ** 2))

    return RobotTrajectoryData(
        robot_name=traj.robot_name,
        fps=float(cfg.output_fps),
        root_pos=root_opt,
        root_rot=root_rot_r,
        dof_pos=dof_opt,
        joint_names=list(joint_names),
        quat_order="xyzw",
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        foot_contact=fc_r,
        com_pos=com_r,
        metadata={
            **traj.metadata,
            "trajectory_opt": {
                "method": cfg.method,
                "output_fps": float(cfg.output_fps),
                "num_keyframes": int(keyframes.sum()),
                "raw_msj": raw_msj,
                "optimized_msj": opt_msj,
                "jerk_reduction_ratio": float(raw_msj / max(opt_msj, 1e-12)),
                "pose_rmse_rad": float(np.sqrt(np.mean((dof_opt - dof_r) ** 2))),
                "keyframe_rmse_rad": float(np.sqrt(np.mean((dof_opt[keyframes] - dof_r[keyframes]) ** 2))),
            },
        },
    )
