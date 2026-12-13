"""Trajectory-level hard physical constraints and MuJoCo feasibility auditing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from video_to_movement.common import quat_xyzw_to_wxyz

from .config import RobotLimits, TrajectoryOptConfig


@dataclass
class _MujocoInspectContext:
    """Cached MuJoCo handles for fast batched FK, collision, and inverse dynamics."""

    model: mj.MjModel
    data: mj.MjData
    floor_id: int
    robot_geoms: List[int]
    foot_l_geoms: List[int]
    foot_r_geoms: List[int]
    qpos_idx: List[int]
    dof_idx: List[int]


def _build_mujoco_context(
    mjcf_xml: Path,
    joint_names: List[str],
    foot_l_bodies: Tuple[str, ...] = ("leg_l6_link", "toe_l6_front"),
    foot_r_bodies: Tuple[str, ...] = ("leg_r6_link", "toe_r6_front"),
) -> _MujocoInspectContext:
    model = mj.MjModel.from_xml_path(str(mjcf_xml))
    data = mj.MjData(model)
    floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    robot_geoms = [
        g
        for g in range(model.ngeom)
        if g != floor_id
        and (model.geom_contype[g] > 0 or model.geom_conaffinity[g] > 0)
    ]

    def _body_coll_geoms(bnames: Tuple[str, ...]) -> List[int]:
        bids = {
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b)
            for b in bnames
        }
        bids.discard(-1)
        geoms = [g for g in robot_geoms if int(model.geom_bodyid[g]) in bids]
        return geoms if geoms else robot_geoms

    foot_l_geoms = _body_coll_geoms(foot_l_bodies)
    foot_r_geoms = _body_coll_geoms(foot_r_bodies)
    qpos_idx: List[int] = []
    dof_idx: List[int] = []
    for name in joint_names:
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint '{name}' not found in MuJoCo model '{mjcf_xml}'.")
        qpos_idx.append(int(model.jnt_qposadr[jid]))
        dof_idx.append(int(model.jnt_dofadr[jid]))
    return _MujocoInspectContext(
        model=model,
        data=data,
        floor_id=floor_id,
        robot_geoms=robot_geoms,
        foot_l_geoms=foot_l_geoms,
        foot_r_geoms=foot_r_geoms,
        qpos_idx=qpos_idx,
        dof_idx=dof_idx,
    )


def compute_effective_position_bounds(
    limits: RobotLimits,
    cfg: TrajectoryOptConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return effective [pos_lo, pos_hi] with soft margin and knee flexion floor."""
    margin = np.minimum(
        cfg.joint_limit_margin_rad,
        0.1 * (limits.pos_max - limits.pos_min),
    )
    pos_lo = limits.pos_min + margin
    pos_hi = limits.pos_max - margin

    if cfg.min_knee_angle_rad > 0.0 and cfg.knee_joints:
        name_to_idx = {name: i for i, name in enumerate(limits.joint_names)}
        for kname in cfg.knee_joints:
            idx = name_to_idx.get(kname)
            if idx is not None:
                pos_lo[idx] = max(
                    pos_lo[idx],
                    min(float(cfg.min_knee_angle_rad), float(pos_hi[idx]) - 1e-3),
                )
    return pos_lo, pos_hi


def project_kinematic_limits(
    dof_pos: np.ndarray,
    dt: float,
    pos_lo: np.ndarray,
    pos_hi: np.ndarray,
    vel_max: np.ndarray,
    acc_max: np.ndarray,
    enforce_vel: bool = True,
    enforce_acc: bool = True,
    max_iters: int = 600,
) -> Tuple[np.ndarray, int]:
    """Project joint trajectory onto position, velocity, and acceleration bounds via FISTA."""
    q = np.clip(dof_pos.astype(np.float64, copy=True), pos_lo[None, :], pos_hi[None, :])
    t_len = q.shape[0]
    if t_len < 2 or (not enforce_vel and not enforce_acc):
        return q, 0

    max_step = 0.96 * vel_max[None, :] * dt
    max_d2 = 0.96 * acc_max[None, :] * (dt ** 2)
    step_alpha = 1.0 / 24.0  # L <= ||D2||_2^2 + 2 * ||D1||_2^2 = 16 + 8 = 24
    y = q.copy()
    t_nes = 1.0
    iters = 0

    for it in range(max_iters):
        iters = it + 1
        grad_q = np.zeros_like(q)
        if enforce_acc and t_len >= 3:
            d2 = y[2:] - 2.0 * y[1:-1] + y[:-2]
            ex_a = np.sign(d2) * np.maximum(0.0, np.abs(d2) - max_d2)
            if np.any(ex_a != 0.0):
                grad_q[1:-1] -= 2.0 * ex_a
                grad_q[:-2] += ex_a
                grad_q[2:] += ex_a

        if enforce_vel:
            d1 = y[1:] - y[:-1]
            ex_v = np.sign(d1) * np.maximum(0.0, np.abs(d1) - max_step)
            if np.any(ex_v != 0.0):
                grad_q[:-1] -= 2.0 * ex_v
                grad_q[1:] += 2.0 * ex_v

        q_next = np.clip(y - step_alpha * grad_q, pos_lo[None, :], pos_hi[None, :])
        if float(np.sum((y - q_next) * (q_next - q))) > 0.0:
            t_nes = 1.0
            y = q_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_nes * t_nes))
            y = q_next + ((t_nes - 1.0) / t_next) * (q_next - q)
            t_nes = t_next
        q = q_next

        vel = np.gradient(q, dt, axis=0)
        vel_ok = (not enforce_vel) or (float(np.max(np.abs(vel) / vel_max[None, :])) <= 1.0)
        acc_ok = True
        if enforce_acc and t_len >= 3:
            acc = np.gradient(vel, dt, axis=0)
            acc_ok = float(np.max(np.abs(acc) / acc_max[None, :])) <= 1.0
        if vel_ok and acc_ok:
            break

    return q, iters


def enforce_ground_non_penetration(
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    mjcf_xml: Path,
    joint_names: List[str],
    ground_height_m: float = 0.0,
    smooth_sigma_frames: float = 2.5,
    target_clearance_m: np.ndarray | None = None,
    enforce_contact: bool = True,
    contact_smooth_sigma_frames: float = 1.5,
    *,
    _ctx: _MujocoInspectContext | None = None,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Align robot collision sole to ground_height + target_clearance with zero floor penetration."""
    ctx = _ctx if _ctx is not None else _build_mujoco_context(mjcf_xml, joint_names)
    t_len = dof_pos.shape[0]
    root_out = root_pos.astype(np.float64, copy=True)
    com_out = np.zeros((t_len, 3), dtype=np.float64)
    q_wxyz = quat_xyzw_to_wxyz(root_rot_xyzw)

    if ctx.floor_id < 0 or not ctx.robot_geoms:
        for t in range(t_len):
            ctx.data.qpos[:3] = root_out[t]
            ctx.data.qpos[3:7] = q_wxyz[t]
            ctx.data.qpos[ctx.qpos_idx] = dof_pos[t]
            mj.mj_kinematics(ctx.model, ctx.data)
            mj.mj_comPos(ctx.model, ctx.data)
            com_out[t] = ctx.data.subtree_com[0]
        return root_out, com_out, 0.0, 0

    min_floor_dist = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len):
        ctx.data.qpos[:3] = root_out[t]
        ctx.data.qpos[3:7] = q_wxyz[t]
        ctx.data.qpos[ctx.qpos_idx] = dof_pos[t]
        mj.mj_kinematics(ctx.model, ctx.data)
        mj.mj_comPos(ctx.model, ctx.data)
        min_floor_dist[t] = min(
            float(mj.mj_geomDistance(ctx.model, ctx.data, ctx.floor_id, g, 2.0, None))
            for g in ctx.robot_geoms
        )
        com_out[t] = ctx.data.subtree_com[0]

    if enforce_contact:
        clr = (
            np.maximum(0.0, np.asarray(target_clearance_m, dtype=np.float64))
            if target_clearance_m is not None
            else np.zeros(t_len, dtype=np.float64)
        )
        desired = float(ground_height_m) + clr
        dz_raw = desired - min_floor_dist
        if t_len >= 5 and contact_smooth_sigma_frames > 0.1:
            dz_smooth = gaussian_filter1d(
                dz_raw, sigma=float(contact_smooth_sigma_frames), mode="nearest"
            )
        else:
            dz_smooth = dz_raw
        dz_final = np.maximum(dz_smooth, float(ground_height_m) - min_floor_dist)
        root_out[:, 2] += dz_final
        com_out[:, 2] += dz_final
        max_lift_m = float(np.max(np.maximum(0.0, dz_final))) if t_len > 0 else 0.0
        lifted_frames = int(np.sum(dz_final > 1e-4))
        return root_out, com_out, max_lift_m, lifted_frames

    req_lift = np.maximum(0.0, float(ground_height_m) - min_floor_dist)
    lifted_frames = int(np.sum(req_lift > 1e-4))
    max_lift_m = float(np.max(req_lift)) if t_len > 0 else 0.0

    if max_lift_m > 1e-6:
        env = req_lift.copy()
        if t_len >= 5 and smooth_sigma_frames > 0.1:
            for _ in range(3):
                env = np.maximum(
                    req_lift,
                    gaussian_filter1d(env, sigma=float(smooth_sigma_frames), mode="nearest"),
                )
        root_out[:, 2] += env
        com_out[:, 2] += env
        max_lift_m = float(np.max(env))

    return root_out, com_out, max_lift_m, lifted_frames


def audit_physical_constraints(
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    dof_vel: np.ndarray,
    dof_acc: np.ndarray,
    fps: float,
    limits: RobotLimits,
    cfg: TrajectoryOptConfig,
    target_clearance_m: np.ndarray | None = None,
    *,
    _ctx: _MujocoInspectContext | None = None,
) -> Dict[str, float]:
    """Compute kinematic, geometric (self-collision/floor/grounding), and upper-body ID stats."""
    t_len = dof_pos.shape[0]
    pos_viol = (dof_pos < limits.pos_min[None, :] - 1e-4) | (
        dof_pos > limits.pos_max[None, :] + 1e-4
    )
    vel_ratio = np.abs(dof_vel) / limits.vel_max[None, :]
    acc_ratio = np.abs(dof_acc) / limits.acc_max[None, :]

    name_to_idx = {name: i for i, name in enumerate(limits.joint_names)}
    knee_indices = [name_to_idx[n] for n in cfg.knee_joints if n in name_to_idx]
    min_knee_rad = (
        float(np.min(dof_pos[:, knee_indices])) if knee_indices and t_len > 0 else 0.0
    )

    metrics: Dict[str, float] = {
        "pos_limit_violation_rate": float(np.mean(pos_viol)),
        "vel_limit_violation_rate": float(np.mean(np.abs(dof_vel) > limits.vel_max[None, :] + 1e-3)),
        "acc_limit_violation_rate": float(np.mean(np.abs(dof_acc) > limits.acc_max[None, :] + 1e-2)),
        "peak_vel_ratio": float(np.max(vel_ratio)) if t_len > 0 else 0.0,
        "peak_acc_ratio": float(np.max(acc_ratio)) if t_len > 0 else 0.0,
        "min_knee_angle_rad": min_knee_rad,
    }

    if limits.mjcf_xml is None or not Path(limits.mjcf_xml).is_file() or t_len == 0:
        return metrics

    ctx = (
        _ctx
        if _ctx is not None
        else _build_mujoco_context(
            Path(limits.mjcf_xml),
            limits.joint_names,
            foot_l_bodies=limits.foot_l_bodies,
            foot_r_bodies=limits.foot_r_bodies,
        )
    )
    dt = 1.0 / max(float(fps), 1e-3)
    root_vel = np.gradient(root_pos, dt, axis=0) if t_len > 1 else np.zeros_like(root_pos)
    root_acc = np.gradient(root_vel, dt, axis=0) if t_len > 1 else np.zeros_like(root_pos)
    q_wxyz = quat_xyzw_to_wxyz(root_rot_xyzw)

    upper_indices = [
        i for i, grp in enumerate(limits.groups) if grp in {"waist", "left_arm", "right_arm"}
    ]
    if not upper_indices:
        upper_indices = list(range(len(limits.joint_names)))
    upper_dof_idx = np.asarray(ctx.dof_idx, dtype=int)[upper_indices]

    can_check_ground = ctx.floor_id >= 0 and bool(ctx.robot_geoms)
    sc_frames = 0
    worst_sc_m = 0.0
    gnd_pen_frames = 0
    worst_gp_m = 0.0
    min_foot_dist = np.zeros(t_len, dtype=np.float64)
    upper_tau_ratios: List[np.ndarray] = []

    # Collision and floor-clearance check pass with contacts enabled
    for t in range(t_len):
        ctx.data.qpos[:3] = root_pos[t]
        ctx.data.qpos[3:7] = q_wxyz[t]
        ctx.data.qpos[ctx.qpos_idx] = dof_pos[t]
        mj.mj_fwdPosition(ctx.model, ctx.data)

        has_sc = False
        for ci in range(ctx.data.ncon):
            c = ctx.data.contact[ci]
            if c.dist >= -0.002:
                continue
            if c.geom1 == ctx.floor_id or c.geom2 == ctx.floor_id:
                continue
            has_sc = True
            worst_sc_m = max(worst_sc_m, float(-c.dist))
        if has_sc:
            sc_frames += 1

        if can_check_ground:
            geom_dists = {
                g: float(mj.mj_geomDistance(ctx.model, ctx.data, ctx.floor_id, g, 2.0, None))
                for g in ctx.robot_geoms
            }
            min_fd = min(geom_dists.values())
            pen_m = max(0.0, float(cfg.ground_height_m) - min_fd)
            if pen_m > 0.001:
                gnd_pen_frames += 1
                worst_gp_m = max(worst_gp_m, pen_m)
            min_l = min(geom_dists[g] for g in ctx.foot_l_geoms)
            min_r = min(geom_dists[g] for g in ctx.foot_r_geoms)
            min_foot_dist[t] = min(min_l, min_r) - float(cfg.ground_height_m)

    # Estimate upper-body torque with contacts disabled and a nonrotating base.
    prev_disableflags = int(ctx.model.opt.disableflags)
    ctx.model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    try:
        for t in range(t_len):
            ctx.data.qpos[:3] = root_pos[t]
            ctx.data.qpos[3:7] = q_wxyz[t]
            ctx.data.qpos[ctx.qpos_idx] = dof_pos[t]
            ctx.data.qvel[:3] = root_vel[t]
            ctx.data.qvel[3:6] = 0.0
            ctx.data.qvel[ctx.dof_idx] = dof_vel[t]
            ctx.data.qacc[:3] = root_acc[t]
            ctx.data.qacc[3:6] = 0.0
            ctx.data.qacc[ctx.dof_idx] = dof_acc[t]
            mj.mj_inverse(ctx.model, ctx.data)
            tau_u = np.abs(ctx.data.qfrc_inverse[upper_dof_idx])
            upper_tau_ratios.append(tau_u / limits.torque_max[upper_indices])
    finally:
        ctx.model.opt.disableflags = prev_disableflags

    upper_mat = np.asarray(upper_tau_ratios, dtype=np.float64)
    metrics.update(
        {
            "self_collision_frame_rate": float(sc_frames / t_len),
            "worst_self_collision_mm": float(worst_sc_m * 1000.0),
            "upper_body_peak_torque_ratio": float(np.max(upper_mat)),
            "upper_body_torque_violation_rate": float(np.mean(np.any(upper_mat > 1.0, axis=1))),
        }
    )
    if can_check_ground:
        grounded = (
            np.asarray(target_clearance_m, dtype=np.float64) < 1e-3
            if target_clearance_m is not None
            else np.ones(t_len, dtype=bool)
        )
        grounded_vals = np.maximum(0.0, min_foot_dist[grounded])
        metrics["ground_penetration_frame_rate"] = float(gnd_pen_frames / t_len)
        metrics["worst_ground_penetration_mm"] = float(worst_gp_m * 1000.0)
        metrics["grounded_foot_float_median_mm"] = (
            float(np.median(grounded_vals) * 1000.0) if np.any(grounded) else 0.0
        )
        metrics["grounded_foot_float_p95_mm"] = (
            float(np.percentile(grounded_vals, 95.0) * 1000.0) if np.any(grounded) else 0.0
        )
        metrics["grounded_foot_float_max_mm"] = (
            float(np.max(grounded_vals) * 1000.0) if np.any(grounded) else 0.0
        )
        metrics["airborne_frame_ratio"] = float(np.mean(~grounded))
        metrics["max_airborne_clearance_mm"] = (
            float(np.max(target_clearance_m) * 1000.0)
            if target_clearance_m is not None and t_len > 0
            else 0.0
        )
    return metrics


def summarize_physical_feasibility(
    audit: dict[str, float], cfg: TrajectoryOptConfig,
) -> dict[str, str | list[str]]:
    """Summarize the checks on the exported trajectory, including unavailable checks."""
    checks = {
        "joint_position": ("pos_limit_violation_rate", 0.0),
        "self_collision": ("self_collision_frame_rate", 0.0),
        "ground_penetration": ("ground_penetration_frame_rate", 0.0),
        "upper_body_torque_estimate": ("upper_body_torque_violation_rate", 0.0),
    }
    if cfg.enforce_velocity_limits:
        checks["joint_velocity"] = ("peak_vel_ratio", 1.0 + 1e-9)
    if cfg.enforce_acceleration_limits:
        checks["joint_acceleration"] = ("peak_acc_ratio", 1.0 + 1e-9)

    violations = []
    unchecked = []
    for check, (metric, ceiling) in checks.items():
        value = audit.get(metric)
        if value is None or not np.isfinite(value):
            unchecked.append(check)
        elif value > ceiling:
            violations.append(check)
    status = "failed" if violations else "incomplete" if unchecked else "passed"
    return {"status": status, "violations": violations, "unchecked": unchecked}


def resolve_self_collisions(
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    pos_lo: np.ndarray,
    pos_hi: np.ndarray,
    mjcf_xml: Path,
    joint_names: List[str],
    *,
    target_margin_m: float = 0.008,
    max_passes: int = 15,
    _ctx: _MujocoInspectContext | None = None,
) -> Tuple[np.ndarray, int]:
    """Push colliding body pairs apart using damped MuJoCo contact-normal Jacobians."""
    ctx = _ctx if _ctx is not None else _build_mujoco_context(mjcf_xml, joint_names)
    q = np.clip(dof_pos.astype(np.float64, copy=True), pos_lo[None, :], pos_hi[None, :])
    qw = quat_xyzw_to_wxyz(root_rot_xyzw)
    t_len = q.shape[0]
    jac1 = np.zeros((3, ctx.model.nv), dtype=np.float64)
    jac2 = np.zeros((3, ctx.model.nv), dtype=np.float64)
    push_steps = 0

    for t in range(t_len):
        for _ in range(max_passes):
            ctx.data.qpos[:3] = root_pos[t]
            ctx.data.qpos[3:7] = qw[t]
            ctx.data.qpos[ctx.qpos_idx] = q[t]
            mj.mj_fwdPosition(ctx.model, ctx.data)

            dq = np.zeros(len(ctx.dof_idx), dtype=np.float64)
            n_hit = 0
            for ci in range(ctx.data.ncon):
                c = ctx.data.contact[ci]
                if c.geom1 == ctx.floor_id or c.geom2 == ctx.floor_id or c.dist >= -0.0005:
                    continue
                b1 = int(ctx.model.geom_bodyid[c.geom1])
                b2 = int(ctx.model.geom_bodyid[c.geom2])
                mj.mj_jac(ctx.model, ctx.data, jac1, None, c.pos, b1)
                mj.mj_jac(ctx.model, ctx.data, jac2, None, c.pos, b2)
                normal = c.frame[:3]
                grad = normal @ (jac2[:, ctx.dof_idx] - jac1[:, ctx.dof_idx])
                gn2 = float(np.dot(grad, grad))
                if gn2 > 1e-8:
                    pen = float(-c.dist) + float(target_margin_m)
                    dq += (pen / (gn2 + 1e-3)) * grad
                    n_hit += 1
            if n_hit == 0:
                break
            push_steps += 1
            step = np.clip(dq / n_hit, -0.08, 0.08)
            q[t] = np.clip(q[t] + step, pos_lo, pos_hi)

    return q, push_steps


def enforce_physical_constraints(
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    dof_vel: np.ndarray,
    dof_acc: np.ndarray,
    fps: float,
    limits: RobotLimits,
    cfg: TrajectoryOptConfig,
    target_clearance_m: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, Dict[str, float]]:
    """Enforce trajectory-level hard physical limits and run the MuJoCo feasibility audit."""
    t_len = dof_pos.shape[0]
    dt = 1.0 / max(float(fps), 1e-3)
    pos_lo, pos_hi = compute_effective_position_bounds(limits, cfg)

    root_base = root_pos.astype(np.float64, copy=True)
    if cfg.inplace_root_xy_bound_m > 0.0:
        xy_norm = np.linalg.norm(root_base[:, :2], axis=1)
        over = xy_norm > cfg.inplace_root_xy_bound_m
        if np.any(over):
            root_base[over, :2] *= (cfg.inplace_root_xy_bound_m / xy_norm[over])[:, None]

    has_mjcf = limits.mjcf_xml is not None and Path(limits.mjcf_xml).is_file()
    shared_ctx = (
        _build_mujoco_context(
            Path(limits.mjcf_xml),
            limits.joint_names,
            foot_l_bodies=limits.foot_l_bodies,
            foot_r_bodies=limits.foot_r_bodies,
        )
        if has_mjcf
        else None
    )
    acc_max_eff = limits.acc_max.astype(np.float64, copy=True)

    dof_out, proj_iters = project_kinematic_limits(
        dof_pos=dof_pos,
        dt=dt,
        pos_lo=pos_lo,
        pos_hi=pos_hi,
        vel_max=limits.vel_max,
        acc_max=acc_max_eff,
        enforce_vel=cfg.enforce_velocity_limits,
        enforce_acc=cfg.enforce_acceleration_limits,
    )

    sc_push_steps = 0
    if cfg.enforce_self_collision_resolution and shared_ctx is not None:
        for _ in range(4):
            q_pushed, steps = resolve_self_collisions(
                root_pos=root_base,
                root_rot_xyzw=root_rot_xyzw,
                dof_pos=dof_out,
                pos_lo=pos_lo,
                pos_hi=pos_hi,
                mjcf_xml=Path(limits.mjcf_xml),
                joint_names=limits.joint_names,
                target_margin_m=cfg.self_collision_margin_m,
                _ctx=shared_ctx,
            )
            sc_push_steps += steps
            if steps == 0:
                break
            dof_out, extra_iters = project_kinematic_limits(
                dof_pos=q_pushed,
                dt=dt,
                pos_lo=pos_lo,
                pos_hi=pos_hi,
                vel_max=limits.vel_max,
                acc_max=acc_max_eff,
                enforce_vel=cfg.enforce_velocity_limits,
                enforce_acc=cfg.enforce_acceleration_limits,
            )
            proj_iters += extra_iters

    def _compute_vel_acc(q_cur: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.array_equal(q_cur, dof_pos):
            return dof_vel.astype(np.float64, copy=True), dof_acc.astype(np.float64, copy=True)
        if q_cur.shape[0] > 1:
            v = np.gradient(q_cur, dt, axis=0)
            a = np.gradient(v, dt, axis=0)
            return v, a
        return np.zeros_like(q_cur), np.zeros_like(q_cur)

    vel_out, acc_out = _compute_vel_acc(dof_out)

    com_out: np.ndarray | None = None
    max_lift_m = 0.0
    lifted_frames = 0
    if cfg.enforce_ground_non_penetration and shared_ctx is not None:
        root_out, com_out, max_lift_m, lifted_frames = enforce_ground_non_penetration(
            root_pos=root_base,
            root_rot_xyzw=root_rot_xyzw,
            dof_pos=dof_out,
            mjcf_xml=Path(limits.mjcf_xml),
            joint_names=limits.joint_names,
            ground_height_m=cfg.ground_height_m,
            smooth_sigma_frames=cfg.ground_lift_smooth_sigma_frames,
            target_clearance_m=target_clearance_m,
            enforce_contact=cfg.enforce_ground_contact,
            contact_smooth_sigma_frames=cfg.ground_contact_smooth_sigma_frames,
            _ctx=shared_ctx,
        )
    else:
        root_out = root_base.copy()

    audit = audit_physical_constraints(
        root_pos=root_out,
        root_rot_xyzw=root_rot_xyzw,
        dof_pos=dof_out,
        dof_vel=vel_out,
        dof_acc=acc_out,
        fps=fps,
        limits=limits,
        cfg=cfg,
        target_clearance_m=target_clearance_m,
        _ctx=shared_ctx,
    )

    upper_indices = [
        i for i, grp in enumerate(limits.groups) if grp in {"waist", "left_arm", "right_arm"}
    ]
    if not upper_indices:
        upper_indices = list(range(len(limits.joint_names)))

    if cfg.enforce_upper_body_torque_limit and shared_ctx is not None and t_len >= 3:
        for _ in range(3):
            peak_tau = float(audit.get("upper_body_peak_torque_ratio", 0.0))
            if peak_tau <= 1.0:
                break
            scale = max(0.25, min(0.90, 0.88 / peak_tau))
            acc_max_eff[upper_indices] *= scale
            dof_out, t_iters = project_kinematic_limits(
                dof_pos=dof_out,
                dt=dt,
                pos_lo=pos_lo,
                pos_hi=pos_hi,
                vel_max=limits.vel_max,
                acc_max=acc_max_eff,
                enforce_vel=cfg.enforce_velocity_limits,
                enforce_acc=True,
            )
            proj_iters += t_iters
            if cfg.enforce_self_collision_resolution:
                q_pushed, steps = resolve_self_collisions(
                    root_pos=root_base,
                    root_rot_xyzw=root_rot_xyzw,
                    dof_pos=dof_out,
                    pos_lo=pos_lo,
                    pos_hi=pos_hi,
                    mjcf_xml=Path(limits.mjcf_xml),
                    joint_names=limits.joint_names,
                    target_margin_m=cfg.self_collision_margin_m,
                    _ctx=shared_ctx,
                )
                sc_push_steps += steps
                if steps > 0:
                    dof_out, extra_iters = project_kinematic_limits(
                        dof_pos=q_pushed,
                        dt=dt,
                        pos_lo=pos_lo,
                        pos_hi=pos_hi,
                        vel_max=limits.vel_max,
                        acc_max=acc_max_eff,
                        enforce_vel=cfg.enforce_velocity_limits,
                        enforce_acc=True,
                    )
                    proj_iters += extra_iters
            vel_out, acc_out = _compute_vel_acc(dof_out)
            if cfg.enforce_ground_non_penetration:
                root_out, com_out, max_lift_m, lifted_frames = enforce_ground_non_penetration(
                    root_pos=root_base,
                    root_rot_xyzw=root_rot_xyzw,
                    dof_pos=dof_out,
                    mjcf_xml=Path(limits.mjcf_xml),
                    joint_names=limits.joint_names,
                    ground_height_m=cfg.ground_height_m,
                    smooth_sigma_frames=cfg.ground_lift_smooth_sigma_frames,
                    target_clearance_m=target_clearance_m,
                    enforce_contact=cfg.enforce_ground_contact,
                    contact_smooth_sigma_frames=cfg.ground_contact_smooth_sigma_frames,
                    _ctx=shared_ctx,
                )
            audit = audit_physical_constraints(
                root_pos=root_out,
                root_rot_xyzw=root_rot_xyzw,
                dof_pos=dof_out,
                dof_vel=vel_out,
                dof_acc=acc_out,
                fps=fps,
                limits=limits,
                cfg=cfg,
                target_clearance_m=target_clearance_m,
                _ctx=shared_ctx,
            )

    audit["kinematic_projection_iters"] = float(proj_iters)
    audit["self_collision_push_steps"] = float(sc_push_steps)
    audit["max_ground_lift_mm"] = float(max_lift_m * 1000.0)
    audit["ground_lifted_frames"] = float(lifted_frames)
    return root_out, dof_out, vel_out, acc_out, com_out, audit
