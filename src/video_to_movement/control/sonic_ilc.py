"""Closed-loop physics-in-the-loop Iterative Learning Control (ILC) for frozen SONIC trackers.

Robot-agnostic and simulator-agnostic via dependency inversion: accepts any
rollout callback returning `(sim_root_pos, sim_dof_pos, survived_steps, payload)`
and monotonically refines the deployable 50 Hz `SonicMotionClip` with Armijo
step-size backtracking.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from video_to_movement.common import RobotTrajectoryData

from .config import ControlConfig, SonicILCConfig
from .sonic_tracker import SonicMotionClip, _resolve_joint_mappings

RolloutOutput = Tuple[np.ndarray, np.ndarray, int, Any]
RolloutCallback = Callable[[SonicMotionClip], RolloutOutput]
BatchRolloutCallback = Callable[[Sequence[SonicMotionClip]], List[RolloutOutput]]


@dataclass
class SonicILCResult:
    """Output of closed-loop SONIC ILC refinement."""

    best_clip: SonicMotionClip
    best_payload: Any
    accepted_iters: int
    evals_run: int
    init_score: float
    best_score: float
    ilc_time_s: float


def _score_rollout(
    sim_root_pos: np.ndarray,
    sim_dof_pos: np.ndarray,
    survived_steps: int,
    ref_traj: RobotTrajectoryData,
    target_xy: np.ndarray,
) -> float:
    """Scalar tracking objective (lower is better; falls receive a hard penalty)."""
    n_tot = int(ref_traj.dof_pos.shape[0])
    n_ok = int(survived_steps)
    if n_ok < n_tot:
        return 1e6 + float(n_tot - n_ok)
    jrmse = float(np.sqrt(np.mean((sim_dof_pos[:n_ok] - ref_traj.dof_pos[:n_ok]) ** 2)))
    fps = max(float(ref_traj.fps), 1.0)
    dt = 1.0 / fps
    sim_xy = sim_root_pos[:n_ok, :2] - sim_root_pos[0, :2]
    t_xy = target_xy[:n_ok] - target_xy[0]
    sig = max(1.0, 0.15 * fps)
    v_sim = np.gradient(gaussian_filter1d(sim_xy, sig, axis=0), dt, axis=0)
    v_tgt = np.gradient(gaussian_filter1d(t_xy, sig, axis=0), dt, axis=0)
    v_err = float(np.sqrt(np.mean(np.sum((v_sim - v_tgt) ** 2, axis=1))))
    p_err = float(np.mean(np.linalg.norm(sim_xy - t_xy, axis=1)))
    return 2.5 * jrmse + 0.65 * v_err + 0.25 * p_err


def _compute_policy_joint_gains(
    joint_groups_xml: Sequence[str],
    xml_to_pol: np.ndarray,
    ilc_cfg: SonicILCConfig,
) -> np.ndarray:
    """Build per-joint policy-space ILC gains from robot-agnostic joint groups (protecting distal ankles)."""
    n_pol = len(xml_to_pol)
    groups_pol = [str(joint_groups_xml[int(xml_to_pol[i])]) for i in range(n_pol)]
    leg_l = [i for i, g in enumerate(groups_pol) if g == "left_leg"]
    leg_r = [i for i, g in enumerate(groups_pol) if g == "right_leg"]
    distal_ankles = set(leg_l[-2:] + leg_r[-2:])

    gains = np.empty(n_pol, dtype=np.float64)
    for i, g in enumerate(groups_pol):
        if "arm" in g:
            gains[i] = ilc_cfg.arm_gain
        elif "waist" in g:
            gains[i] = ilc_cfg.waist_gain
        elif i in distal_ankles:
            gains[i] = ilc_cfg.ankle_gain
        else:
            gains[i] = ilc_cfg.leg_gain
    return gains


def refine_sonic_clip_ilc(
    *,
    ref_traj: RobotTrajectoryData,
    base_clip: SonicMotionClip,
    control_config: ControlConfig,
    rollout_fn: RolloutCallback,
    joint_groups_xml: Sequence[str],
    initial_rollout: RolloutOutput,
    target_xy: np.ndarray | None = None,
    ilc_cfg: SonicILCConfig | None = None,
    batch_rollout_fn: BatchRolloutCallback | None = None,
) -> SonicILCResult:
    """Monotonically refine a deployable 50 Hz SonicMotionClip via closed-loop ILC.

    Updates smooth planar velocity (`body_pos[:, :2]`), bounded torso tilt (`body_quat`),
    and ankle-safe joint pre-compensation (`joint_pos`, `joint_vel`) within configured
    joint limits, keeping only strictly improving zero-fall iterates.
    """
    t0 = time.perf_counter()
    cfg = ilc_cfg or control_config.rl_tracker.sonic.ilc
    t_len = int(ref_traj.dof_pos.shape[0])
    fps = float(ref_traj.fps)
    dt = 1.0 / max(fps, 1.0)

    tgt_xy = (
        np.asarray(target_xy, dtype=np.float64)[:t_len]
        if target_xy is not None
        else (ref_traj.root_pos[:, :2] - ref_traj.root_pos[0, :2])
    )
    init_root, init_dof, init_ok, init_payload = initial_rollout
    init_score = _score_rollout(init_root, init_dof, init_ok, ref_traj, tgt_xy)

    best_clip = base_clip
    best_payload = init_payload
    best_score = init_score
    accepted = 0
    evals_run = 0

    if not cfg.enabled or cfg.max_evals <= 0 or init_ok < t_len or t_len < 4:
        return SonicILCResult(
            best_clip=best_clip,
            best_payload=best_payload,
            accepted_iters=0,
            evals_run=0,
            init_score=init_score,
            best_score=best_score,
            ilc_time_s=time.perf_counter() - t0,
        )

    _, _, xml_to_pol, _, jdir_pol, _ = _resolve_joint_mappings(control_config)
    margin = float(control_config.soft_limit_margin_rad)
    lo_xml = control_config.pos_min_xml + margin
    hi_xml = control_config.pos_max_xml - margin
    pos_lo_pol = np.minimum(jdir_pol * lo_xml[xml_to_pol], jdir_pol * hi_xml[xml_to_pol])
    pos_hi_pol = np.maximum(jdir_pol * lo_xml[xml_to_pol], jdir_pol * hi_xml[xml_to_pol])
    q_gains = _compute_policy_joint_gains(joint_groups_xml, xml_to_pol, cfg)

    sig_v = max(1.5, cfg.vel_sigma_s * fps)
    sig_q = max(1.0, cfg.joint_sigma_s * fps)
    v_tgt = np.gradient(gaussian_filter1d(tgt_xy, sig_v, axis=0), dt, axis=0)
    q_tgt_pol = ref_traj.dof_pos[:, xml_to_pol] * jdir_pol[None, :]

    base_pos = base_clip.body_pos.copy()
    base_quat_xyzw = base_clip.body_quat[:, [1, 2, 3, 0]].copy()
    base_q_pol = base_clip.joint_pos.copy()
    v_base = np.gradient(base_pos[:, :2], dt, axis=0)

    cum_dv_xy = np.zeros((t_len, 2), dtype=np.float64)
    cum_tilt_world = np.zeros((t_len, 2), dtype=np.float64)
    cum_dq_pol = np.zeros_like(base_q_pol)

    cur_root, cur_dof = init_root, init_dof
    step_scale = 1.0
    tcap = np.deg2rad(cfg.tilt_cap_deg)

    def _build_candidate(scale: float, e_v: np.ndarray, e_q: np.ndarray):
        cand_dv_xy = np.clip(cum_dv_xy + (scale * cfg.vel_gain) * e_v, -0.75, 0.75)
        cand_tilt = cum_tilt_world + e_v * np.deg2rad(scale * cfg.tilt_gain_deg_per_mps)
        tn = np.linalg.norm(cand_tilt, axis=1, keepdims=True)
        cand_tilt = np.where(tn > tcap, cand_tilt * (tcap / np.maximum(tn, 1e-8)), cand_tilt)
        cand_dq_pol = np.clip(
            cum_dq_pol + e_q * (scale * q_gains)[None, :],
            -cfg.joint_cap_rad,
            cfg.joint_cap_rad,
        )
        new_pos = base_pos.copy()
        v_new = v_base + cand_dv_xy
        new_pos[1:, :2] = base_pos[0, :2] + np.cumsum(0.5 * (v_new[:-1] + v_new[1:]) * dt, axis=0)

        rotvecs = np.column_stack([-cand_tilt[:, 1], cand_tilt[:, 0], np.zeros(t_len)])
        q_new_xyzw = (Rotation.from_rotvec(rotvecs) * Rotation.from_quat(base_quat_xyzw)).as_quat()
        new_quat_wxyz = q_new_xyzw[:, [3, 0, 1, 2]]
        for t in range(1, t_len):
            if np.dot(new_quat_wxyz[t], new_quat_wxyz[t - 1]) < 0.0:
                new_quat_wxyz[t] *= -1.0

        new_q_pol = np.clip(base_q_pol + cand_dq_pol, pos_lo_pol[None, :], pos_hi_pol[None, :])
        new_qd_pol = np.gradient(new_q_pol, dt, axis=0)
        cand_clip = SonicMotionClip(
            body_pos=new_pos,
            body_quat=new_quat_wxyz,
            joint_pos=new_q_pol,
            joint_vel=new_qd_pol,
            fps=fps,
            name=base_clip.name,
        )
        return cand_clip, cand_dv_xy, cand_tilt, cand_dq_pol

    while evals_run < cfg.max_evals:
        sim_xy = cur_root[:t_len, :2] - cur_root[0, :2]
        v_sim = np.gradient(gaussian_filter1d(sim_xy, sig_v, axis=0), dt, axis=0)
        e_v = v_tgt - v_sim
        q_sim_pol = cur_dof[:t_len, xml_to_pol] * jdir_pol[None, :]
        e_q = gaussian_filter1d(q_tgt_pol - q_sim_pol, sigma=sig_q, axis=0, mode="nearest")

        rem = cfg.max_evals - evals_run
        if batch_rollout_fn is not None and rem >= 2:
            # Parallel speculative line search: evaluate full step and half step concurrently
            scales = [step_scale, 0.5 * step_scale]
            built = [_build_candidate(sc, e_v, e_q) for sc in scales]
            outs = batch_rollout_fn([b[0] for b in built])
            evals_run += len(outs)
            best_idx = -1
            wave_best_score = best_score
            for idx_c, (c_root, c_dof, c_ok, c_payload) in enumerate(outs):
                sc_val = _score_rollout(c_root, c_dof, c_ok, ref_traj, tgt_xy)
                if sc_val < wave_best_score:
                    wave_best_score = sc_val
                    best_idx = idx_c
            if best_idx >= 0:
                best_score = wave_best_score
                best_clip, cum_dv_xy, cum_tilt_world, cum_dq_pol = built[best_idx]
                cur_root, cur_dof, _, best_payload = outs[best_idx]
                accepted += 1
            elif step_scale > 0.25:
                step_scale *= 0.25
            else:
                break
        else:
            evals_run += 1
            cand_clip, cand_dv_xy, cand_tilt, cand_dq_pol = _build_candidate(step_scale, e_v, e_q)
            c_root, c_dof, c_ok, c_payload = rollout_fn(cand_clip)
            c_score = _score_rollout(c_root, c_dof, c_ok, ref_traj, tgt_xy)

            if c_score < best_score:
                best_score = c_score
                best_clip = cand_clip
                best_payload = c_payload
                cur_root, cur_dof = c_root, c_dof
                cum_dv_xy, cum_tilt_world, cum_dq_pol = cand_dv_xy, cand_tilt, cand_dq_pol
                accepted += 1
            elif step_scale > 0.25:
                step_scale *= 0.5
            else:
                break

    return SonicILCResult(
        best_clip=best_clip,
        best_payload=best_payload,
        accepted_iters=accepted,
        evals_run=evals_run,
        init_score=init_score,
        best_score=best_score,
        ilc_time_s=time.perf_counter() - t0,
    )
