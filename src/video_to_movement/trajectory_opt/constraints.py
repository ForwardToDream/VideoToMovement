"""Non-destructive MuJoCo physical feasibility auditing for robot trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco as mj
import numpy as np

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
    foot_l_bodies: Tuple[str, ...] = (),
    foot_r_bodies: Tuple[str, ...] = (),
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
    return_com: bool = False,
) -> Dict[str, float] | Tuple[Dict[str, float], np.ndarray | None]:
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
        return (metrics, None) if return_com else metrics

    ctx = _build_mujoco_context(
        Path(limits.mjcf_xml),
        limits.joint_names,
        foot_l_bodies=limits.foot_l_bodies,
        foot_r_bodies=limits.foot_r_bodies,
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
    com_out = np.zeros((t_len, 3), dtype=np.float64)
    upper_tau_ratios: List[np.ndarray] = []

    for t in range(t_len):
        ctx.data.qpos[:3] = root_pos[t]
        ctx.data.qpos[3:7] = q_wxyz[t]
        ctx.data.qpos[ctx.qpos_idx] = dof_pos[t]
        mj.mj_fwdPosition(ctx.model, ctx.data)
        com_out[t] = ctx.data.subtree_com[0]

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
    return (metrics, com_out) if return_com else metrics


def summarize_physical_feasibility(
    audit: dict[str, float],
    cfg: TrajectoryOptConfig,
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
