"""Adaptive rhythm-preserving B-spline, quintic, and Savitzky-Golay trajectory optimizers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline, CubicSpline
from scipy.signal import butter, savgol_filter, sosfiltfilt
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from video_to_movement.common import (
    RobotTrajectoryData,
    align_quat_hemisphere,
    quat_wxyz_to_xyzw,
    require_joint_order,
)

from .config import RobotLimits, TrajectoryOptConfig
from .constraints import enforce_physical_constraints, summarize_physical_feasibility


def resample_trajectory(
    traj: RobotTrajectoryData,
    target_fps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Resample root_pos, root_rot (xyzw), dof_pos, foot_contact, com_pos to target_fps."""
    t_in_len = traj.root_pos.shape[0]
    if t_in_len == 0:
        raise ValueError("Cannot resample an empty trajectory")
    t_in = np.arange(t_in_len, dtype=np.float64) / float(traj.fps)
    q_in = traj.root_rot.astype(np.float64, copy=True)
    if traj.quat_order == "wxyz":
        q_in = quat_wxyz_to_xyzw(q_in)
    elif traj.quat_order != "xyzw":
        raise ValueError(f"Unsupported quat_order={traj.quat_order!r}")
    q_in = align_quat_hemisphere(q_in)
    if t_in_len < 2 or abs(traj.fps - target_fps) < 1e-6:
        return (
            traj.root_pos.astype(np.float64).copy(),
            q_in,
            traj.dof_pos.astype(np.float64).copy(),
            traj.foot_contact.copy() if traj.foot_contact is not None else None,
            traj.com_pos.astype(np.float64).copy() if traj.com_pos is not None else None,
            t_in,
        )

    duration = t_in[-1]
    n_out = max(2, int(round(duration * target_fps)) + 1)
    t_out = np.linspace(0.0, duration, n_out, dtype=np.float64)

    root_pos = CubicSpline(t_in, traj.root_pos.astype(np.float64), axis=0)(t_out)
    dof_pos = CubicSpline(t_in, traj.dof_pos.astype(np.float64), axis=0)(t_out)

    root_rot = align_quat_hemisphere(Slerp(t_in, R.from_quat(q_in))(t_out).as_quat())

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

    sig = dof_pos[:, feat_idx].astype(np.float64)
    nyq = 0.5 * float(fps)
    if t_len >= 15 and nyq > 3.5:
        sos = butter(3, 3.0 / nyq, btype="low", output="sos")
        sig = sosfiltfilt(sos, sig, axis=0, padlen=min(3 * (2 * len(sos) + 1), t_len - 1))

    vel = np.gradient(sig, 1.0 / fps, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    thr = float(np.percentile(speed, cfg.velocity_peak_percentile))

    peaks = [
        t
        for t in range(1, t_len - 1)
        if speed[t] >= thr and speed[t] >= speed[t - 1] and speed[t] >= speed[t + 1]
    ]
    min_gap = max(1, int(round(cfg.min_keyframe_gap_s * fps)))
    selected: list[int] = []
    for p in sorted(peaks, key=lambda idx: float(speed[idx]), reverse=True):
        if all(abs(p - s) >= min_gap for s in selected):
            selected.append(p)

    win = max(1, int(round(cfg.keyframe_window_s * fps)))
    for t in selected:
        mask[max(0, t - win) : min(t_len, t + win + 1)] = True
    mask[0] = True
    mask[-1] = True
    return mask


@dataclass(frozen=True)
class _SparseBsplineBasis:
    """Reusable sparse B-spline design and finite-difference operators."""

    knots: np.ndarray
    degree: int
    B: sparse.csc_matrix
    D2: sparse.csc_matrix
    D3: sparse.csc_matrix
    D2tD2: sparse.csc_matrix
    reg_eye: sparse.csc_matrix


def _sparse_diff_matrix(n: int, order: int, dt: float) -> sparse.csc_matrix:
    """Construct sparse finite-difference matrix of given order without dense (T, T) storage."""
    if order == 2:
        inv_dt2 = 1.0 / (dt * dt)
        return sparse.diags(
            [inv_dt2, -2.0 * inv_dt2, inv_dt2],
            offsets=[0, 1, 2],
            shape=(n - 2, n),
            format="csc",
        )
    if order == 3:
        inv_dt3 = 1.0 / (dt ** 3)
        return sparse.diags(
            [-inv_dt3, 3.0 * inv_dt3, -3.0 * inv_dt3, inv_dt3],
            offsets=[0, 1, 2, 3],
            shape=(n - 3, n),
            format="csc",
        )
    raise ValueError(f"Unsupported finite-difference order={order}")


def _build_bspline_basis(
    t: np.ndarray,
    degree: int,
    knot_interval_s: float,
) -> _SparseBsplineBasis:
    n_samples = t.shape[0]
    dt = float(np.mean(np.diff(t)))
    duration = t[-1] - t[0]
    n_internal = max(2, int(round(duration / max(knot_interval_s, dt))) - 1)
    internal = np.linspace(t[0], t[-1], n_internal + 2)[1:-1]
    knots = np.concatenate(
        [np.repeat(t[0], degree + 1), internal, np.repeat(t[-1], degree + 1)]
    )
    B = BSpline.design_matrix(t, knots, degree).tocsc()
    D2 = (_sparse_diff_matrix(n_samples, 2, dt) @ B).tocsc()
    D3 = (_sparse_diff_matrix(n_samples, 3, dt) @ B).tocsc()
    return _SparseBsplineBasis(
        knots=knots,
        degree=degree,
        B=B,
        D2=D2,
        D3=D3,
        D2tD2=(D2.T @ D2).tocsc(),
        reg_eye=sparse.eye(B.shape[1], format="csc") * 1e-8,
    )


def _solve_adaptive_bspline(
    t: np.ndarray,
    y_ref: np.ndarray,
    track_weights: np.ndarray,
    jerk_weights: np.ndarray,
    w_acc: float,
    w_jerk: float,
    degree: int,
    knot_interval_s: float,
    cutoff_hz: float = 3.5,
    basis: _SparseBsplineBasis | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a C^(k-2) B-spline with dt-invariant frequency-calibrated acc & jerk penalties."""
    n_samples = t.shape[0]
    if n_samples <= degree + 2:
        vel = np.gradient(y_ref, t, axis=0)
        acc = np.gradient(vel, t, axis=0)
        return y_ref.copy(), vel, acc

    if basis is None:
        basis = _build_bspline_basis(t, degree=degree, knot_interval_s=knot_interval_s)

    # Continuous-time Butterworth-like cutoff calibration: |H(w)|^2 = 1 / (1 + (w/w_c)^6)
    omega_c = 2.0 * np.pi * max(float(cutoff_hz), 0.2)
    lam_acc = float(w_acc) / (omega_c ** 4)
    lam_jerk = float(w_jerk) / (omega_c ** 6)

    w_t_diag = sparse.diags(track_weights, format="csc")
    # Center jerk weights symmetrically on each 4-point 3rd-difference stencil (t .. t+3)
    w_j_centered = 0.5 * (jerk_weights[1:-2] + jerk_weights[2:-1])
    w_j_diag = sparse.diags(w_j_centered, format="csc")

    lhs = (
        basis.B.T @ w_t_diag @ basis.B
        + lam_acc * basis.D2tD2
        + lam_jerk * (basis.D3.T @ w_j_diag @ basis.D3)
        + basis.reg_eye
    ).tocsc()
    rhs = basis.B.T @ (track_weights[:, None] * y_ref)
    coeffs = np.asarray(spsolve(lhs, rhs), dtype=np.float64).reshape(
        basis.B.shape[1], y_ref.shape[1]
    )

    spline = BSpline(basis.knots, coeffs, basis.degree)
    pos = spline(t)
    vel = spline.derivative(1)(t)
    acc = spline.derivative(2)(t)
    return pos, vel, acc


def _smooth_root_rot_so3(
    t: np.ndarray,
    root_rot_xyzw: np.ndarray,
    track_weights: np.ndarray,
    jerk_weights: np.ndarray,
    w_acc: float,
    w_jerk: float,
    degree: int,
    knot_interval_s: float,
    cutoff_hz: float,
    basis: _SparseBsplineBasis | None = None,
) -> np.ndarray:
    """Smooth root orientation without +/- pi cut-locus flips across multi-turn spins."""
    if root_rot_xyzw.shape[0] <= degree + 2:
        return root_rot_xyzw.copy()

    rots = R.from_quat(root_rot_xyzw)
    mats = rots.as_matrix()
    is_upright = bool(np.min(mats[:, 2, 2]) > 0.25)

    if is_upright:
        # Decompose R = R_z(yaw) * R_tilt so multi-turn yaw unwraps cleanly and tilt stays small
        yaw = np.unwrap(np.arctan2(mats[:, 1, 0], mats[:, 0, 0]))
        z0 = np.zeros_like(yaw)
        r_z_inv = R.from_rotvec(np.column_stack([z0, z0, -yaw]))
        tilt_rv = (r_z_inv * rots).as_rotvec()

        yaw_opt, _, _ = _solve_adaptive_bspline(
            t=t,
            y_ref=yaw[:, None],
            track_weights=track_weights,
            jerk_weights=jerk_weights,
            w_acc=w_acc,
            w_jerk=w_jerk,
            degree=degree,
            knot_interval_s=knot_interval_s,
            cutoff_hz=cutoff_hz,
            basis=basis,
        )
        tilt_opt, _, _ = _solve_adaptive_bspline(
            t=t,
            y_ref=tilt_rv,
            track_weights=track_weights,
            jerk_weights=jerk_weights,
            w_acc=w_acc,
            w_jerk=w_jerk,
            degree=degree,
            knot_interval_s=knot_interval_s,
            cutoff_hz=cutoff_hz,
            basis=basis,
        )
        r_opt = R.from_rotvec(np.column_stack([z0, z0, yaw_opt[:, 0]])) * R.from_rotvec(tilt_opt)
        q_opt = r_opt.as_quat()
    else:
        # Inverted / acrobatic trajectory (e.g. backflips): hemisphere-continuous quaternion B-spline
        q_cont = align_quat_hemisphere(root_rot_xyzw)
        q_smooth, _, _ = _solve_adaptive_bspline(
            t=t,
            y_ref=q_cont,
            track_weights=track_weights,
            jerk_weights=jerk_weights,
            w_acc=w_acc,
            w_jerk=w_jerk,
            degree=degree,
            knot_interval_s=knot_interval_s,
            cutoff_hz=cutoff_hz,
            basis=basis,
        )
        norms = np.maximum(np.linalg.norm(q_smooth, axis=1, keepdims=True), 1e-8)
        q_opt = q_smooth / norms

    return align_quat_hemisphere(q_opt)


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


def optimize_robot_trajectory(
    traj: RobotTrajectoryData,
    limits: RobotLimits,
    cfg: TrajectoryOptConfig,
) -> RobotTrajectoryData:
    """Resample, smooth with adaptive rhythm preservation, and enforce joint limits."""
    require_joint_order(traj, limits.joint_names)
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

    if cfg.method not in {"bspline", "savgol", "quintic_poly"}:
        raise ValueError(
            f"Unsupported trajectory_opt method={cfg.method!r}; "
            "expected one of 'bspline', 'savgol', 'quintic_poly'."
        )

    if t_len == 1:
        dof_opt, root_opt, root_rot_opt = dof_r, root_pos_r, root_rot_r
        dof_vel, dof_acc = np.zeros_like(dof_r), np.zeros_like(dof_r)
    elif cfg.method == "savgol":
        win = min(cfg.savgol_window_length, t_len if t_len % 2 == 1 else t_len - 1)
        if win >= cfg.savgol_polyorder + 2:
            dof_opt = savgol_filter(dof_r, window_length=win, polyorder=cfg.savgol_polyorder, axis=0)
            root_opt = savgol_filter(root_pos_r, window_length=win, polyorder=cfg.savgol_polyorder, axis=0)
        else:
            dof_opt, root_opt = dof_r.copy(), root_pos_r.copy()
        root_rot_opt = root_rot_r.copy()
        dof_vel = np.gradient(dof_opt, dt, axis=0)
        dof_acc = np.gradient(dof_vel, dt, axis=0)
    elif cfg.method == "quintic_poly":
        dof_opt, dof_vel, dof_acc = _smooth_quintic_segments(t, dof_r, cfg.quintic_segment_s)
        root_opt, _, _ = _smooth_quintic_segments(t, root_pos_r, cfg.quintic_segment_s)
        root_rot_opt = root_rot_r.copy()
    else:
        # Per-group tracking scaling combined with adaptive beat-aware jerk penalties
        basis = (
            _build_bspline_basis(t, degree=cfg.bspline_degree, knot_interval_s=cfg.knot_interval_s)
            if t_len > cfg.bspline_degree + 2
            else None
        )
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
                cutoff_hz=cfg.dof_cutoff_hz,
                basis=basis,
            )
            dof_opt[:, cols] = p_g
            dof_vel[:, cols] = v_g
            dof_acc[:, cols] = a_g

        rw = cfg.group_weights.get("root_pos", 2.0)
        rrw = cfg.group_weights.get("root_rot", rw)
        root_opt, _, _ = _solve_adaptive_bspline(
            t=t,
            y_ref=root_pos_r,
            track_weights=track_w * rw,
            jerk_weights=jerk_w,
            w_acc=cfg.weight_acc,
            w_jerk=cfg.weight_jerk,
            degree=cfg.bspline_degree,
            knot_interval_s=cfg.knot_interval_s,
            cutoff_hz=cfg.root_pos_cutoff_hz,
            basis=basis,
        )
        root_rot_opt = _smooth_root_rot_so3(
            t=t,
            root_rot_xyzw=root_rot_r,
            track_weights=track_w * rrw,
            jerk_weights=jerk_w,
            w_acc=cfg.weight_acc,
            w_jerk=cfg.weight_jerk,
            degree=cfg.bspline_degree,
            knot_interval_s=cfg.knot_interval_s,
            cutoff_hz=cfg.root_rot_cutoff_hz,
            basis=basis,
        )

    # Resample retargeted flight-clearance schedule (if present) to output timestamps
    raw_clr = (traj.metadata or {}).get("target_ground_clearance_m")
    target_clr_out: np.ndarray | None = None
    if raw_clr is not None and len(raw_clr) == traj.root_pos.shape[0] and len(raw_clr) > 0:
        t_in_clr = np.arange(len(raw_clr), dtype=np.float64) / float(traj.fps)
        target_clr_out = np.maximum(
            0.0, np.interp(t, t_in_clr, np.asarray(raw_clr, dtype=np.float64))
        )

    # Enforce trajectory-level hard physical constraints & run feasibility audit
    root_opt, dof_opt, dof_vel, dof_acc, com_fk, constraint_audit = enforce_physical_constraints(
        root_pos=root_opt,
        root_rot_xyzw=root_rot_opt,
        dof_pos=dof_opt,
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        fps=cfg.output_fps,
        limits=limits,
        cfg=cfg,
        target_clearance_m=target_clr_out,
    )

    opt_jerk = np.diff(dof_opt, n=3, axis=0) / (dt ** 3) if t_len > 4 else np.zeros((1, dof_opt.shape[1]))
    opt_msj = float(np.mean(opt_jerk ** 2))
    raw_std = np.std(dof_r, axis=0)
    opt_std = np.std(dof_opt, axis=0)
    active = raw_std > 0.02
    amp_retention = (
        float(np.mean(opt_std[active] / np.maximum(raw_std[active], 1e-6)))
        if np.any(active)
        else 1.0
    )
    keyframe_rmse = float(np.sqrt(np.mean((dof_opt[keyframes] - dof_r[keyframes]) ** 2))) if np.any(keyframes) else 0.0

    out_meta = {
        **traj.metadata,
        "trajectory_opt": {
            "method": cfg.method,
            "output_fps": float(cfg.output_fps),
            "num_keyframes": int(keyframes.sum()),
            "raw_msj": raw_msj,
            "optimized_msj": opt_msj,
            "jerk_reduction_ratio": float(raw_msj / max(opt_msj, 1e-12)),
            "pose_rmse_rad": float(np.sqrt(np.mean((dof_opt - dof_r) ** 2))),
            "keyframe_rmse_rad": keyframe_rmse,
            "amplitude_retention_ratio": amp_retention,
        },
        "physical_constraints": constraint_audit,
        "physical_feasibility": summarize_physical_feasibility(constraint_audit, cfg),
    }
    if target_clr_out is not None:
        out_meta["target_ground_clearance_m"] = target_clr_out.tolist()

    return RobotTrajectoryData(
        robot_name=traj.robot_name,
        fps=float(cfg.output_fps),
        root_pos=root_opt,
        root_rot=root_rot_opt,
        dof_pos=dof_opt,
        joint_names=list(joint_names),
        quat_order="xyzw",
        dof_vel=dof_vel,
        dof_acc=dof_acc,
        foot_contact=fc_r,
        com_pos=com_fk if com_fk is not None else com_r,
        metadata=out_meta,
    )
