"""Closed-loop contact-aware physical-compliance ILC for frozen SONIC trackers.

Splits upper and lower body by physical role:
  - Upper body (arms, optional waist): bounded feedforward tracking compensation.
  - Lower body (legs) & planar pelvis XY: smooth physical-compliance projection toward
    the controller's realized ground-friction motion, strictly gated by a zero-fall
    chatter + stance-slip + touchdown-P95 + joint-RMSE objective.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Any, Callable, List, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter1d

from video_to_movement.common import RobotTrajectoryData, compute_foot_contact_diagnostics

from .config import ControlConfig, SonicILCConfig
from .sonic_tracker import SonicMotionClip, _resolve_joint_mappings


@dataclass(frozen=True)
class SonicILCRollout:
    """Simulator-agnostic rollout telemetry consumed by contact-aware SONIC-ILC."""

    sim_root_pos: np.ndarray
    sim_dof_pos: np.ndarray
    survived_steps: int
    payload: Any
    foot_pos_l: np.ndarray | None = None
    foot_pos_r: np.ndarray | None = None
    sim_foot_contact: np.ndarray | None = None


RolloutOutput = Union[SonicILCRollout, Tuple[np.ndarray, np.ndarray, int, Any]]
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


def _normalize_rollout(out: RolloutOutput) -> SonicILCRollout:
    if isinstance(out, SonicILCRollout):
        return out
    sim_root, sim_dof, survived, payload = out
    return SonicILCRollout(
        sim_root_pos=sim_root,
        sim_dof_pos=sim_dof,
        survived_steps=int(survived),
        payload=payload,
    )


def _score_rollout(
    sample: SonicILCRollout,
    ref_traj: RobotTrajectoryData,
    cfg: SonicILCConfig,
) -> float:
    """Scalar contact-aware tracking objective (lower is better; falls receive hard penalty)."""
    n_tot = int(ref_traj.dof_pos.shape[0])
    n_ok = int(sample.survived_steps)
    if n_ok < n_tot:
        return 1e9 + float(n_tot - n_ok)
    jrmse = float(np.sqrt(np.mean((sample.sim_dof_pos[:n_ok] - ref_traj.dof_pos[:n_ok]) ** 2)))
    score = cfg.w_dof_rmse * jrmse
    if (
        sample.foot_pos_l is not None
        and sample.foot_pos_r is not None
        and sample.sim_foot_contact is not None
    ):
        diag = compute_foot_contact_diagnostics(
            sample.foot_pos_l[:n_ok],
            sample.foot_pos_r[:n_ok],
            sample.sim_foot_contact[:n_ok],
            float(ref_traj.fps),
        )
        chatter_pm = float(diag["contact_chatter_per_min"])
        mean_slip_mm = float(diag["mean_slip_m"] or 0.0) * 1000.0
        td_p95_mm = float(diag["touchdown_slip_p95_m"]) * 1000.0
        score += (
            cfg.w_chatter * chatter_pm
            + cfg.w_slip_mm * mean_slip_mm
            + cfg.w_td_slip_p95_mm * td_p95_mm
        )
    return float(score)


def refine_sonic_clip_ilc(
    *,
    ref_traj: RobotTrajectoryData,
    base_clip: SonicMotionClip,
    control_config: ControlConfig,
    rollout_fn: RolloutCallback,
    joint_groups_xml: Sequence[str],
    initial_rollout: RolloutOutput,
    ilc_cfg: SonicILCConfig | None = None,
    batch_rollout_fn: BatchRolloutCallback | None = None,
) -> SonicILCResult:
    """Monotonically refine a deployable 50 Hz SonicMotionClip via contact-aware physical compliance."""
    t0 = time.perf_counter()
    cfg = ilc_cfg or control_config.rl_tracker.sonic.ilc
    t_len = int(ref_traj.dof_pos.shape[0])
    fps = float(ref_traj.fps)
    dt = 1.0 / max(fps, 1.0)

    init_sample = _normalize_rollout(initial_rollout)
    init_score = _score_rollout(init_sample, ref_traj, cfg)

    best_clip = base_clip
    best_sample = init_sample
    best_score = init_score
    accepted = 0
    evals_run = 0

    if not cfg.enabled or cfg.max_evals <= 0 or init_sample.survived_steps < t_len or t_len < 4:
        return SonicILCResult(
            best_clip=best_clip,
            best_payload=best_sample.payload,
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

    groups_pol = [str(joint_groups_xml[int(xml_to_pol[i])]) for i in range(len(xml_to_pol))]
    leg_pol = [i for i, g in enumerate(groups_pol) if "leg" in g]
    arm_pol = [i for i, g in enumerate(groups_pol) if "arm" in g]
    waist_pol = [i for i, g in enumerate(groups_pol) if "waist" in g]

    sig_leg = max(0.5, cfg.leg_smooth_sigma_s * fps)
    sig_xy = max(0.5, cfg.root_xy_smooth_sigma_s * fps)
    sig_arm = max(0.5, cfg.arm_smooth_sigma_s * fps)
    base_q_pol = base_clip.joint_pos.copy()
    alphas = tuple(float(a) for a in cfg.leg_compliance_alphas) or (0.0,)

    while evals_run < cfg.max_evals:
        sim_q_pol = (best_sample.sim_dof_pos[:t_len, xml_to_pol] * jdir_pol[None, :]).astype(np.float64)
        sim_q_smooth = gaussian_filter1d(sim_q_pol, sigma=sig_leg, axis=0, mode="nearest")
        sim_xy_s = gaussian_filter1d(
            best_sample.sim_root_pos[:t_len, :2].astype(np.float64),
            sigma=sig_xy,
            axis=0,
            mode="nearest",
        )
        sim_xy_s += best_clip.body_pos[0, :2] - sim_xy_s[0]

        q_err_s = gaussian_filter1d(best_clip.joint_pos - sim_q_pol, sigma=sig_arm, axis=0, mode="nearest")

        rem = cfg.max_evals - evals_run
        wave_alphas = alphas[:rem]
        cands: List[SonicMotionClip] = []
        for alpha_leg in wave_alphas:
            new_jp = best_clip.joint_pos.copy()
            if leg_pol and alpha_leg > 0.0:
                new_jp[:, leg_pol] = (
                    (1.0 - alpha_leg) * best_clip.joint_pos[:, leg_pol]
                    + alpha_leg * sim_q_smooth[:, leg_pol]
                )
            if arm_pol and cfg.arm_gain > 0.0:
                arm_upd = best_clip.joint_pos[:, arm_pol] + cfg.arm_gain * q_err_s[:, arm_pol]
                new_jp[:, arm_pol] = np.clip(
                    arm_upd,
                    base_q_pol[:, arm_pol] - cfg.joint_cap_rad,
                    base_q_pol[:, arm_pol] + cfg.joint_cap_rad,
                )
            if waist_pol and cfg.waist_gain > 0.0:
                waist_upd = best_clip.joint_pos[:, waist_pol] + cfg.waist_gain * q_err_s[:, waist_pol]
                new_jp[:, waist_pol] = np.clip(
                    waist_upd,
                    base_q_pol[:, waist_pol] - cfg.joint_cap_rad,
                    base_q_pol[:, waist_pol] + cfg.joint_cap_rad,
                )
            new_jp = np.clip(new_jp, pos_lo_pol[None, :], pos_hi_pol[None, :])
            new_jv = np.gradient(new_jp, dt, axis=0)

            new_bp = best_clip.body_pos.copy()
            if alpha_leg > 0.0:
                new_bp[:, :2] = (1.0 - alpha_leg) * best_clip.body_pos[:, :2] + alpha_leg * sim_xy_s
            cands.append(replace(best_clip, body_pos=new_bp, joint_pos=new_jp, joint_vel=new_jv))

        if batch_rollout_fn is not None and len(cands) >= 2:
            outs = [_normalize_rollout(o) for o in batch_rollout_fn(cands)]
        else:
            outs = [_normalize_rollout(rollout_fn(c)) for c in cands]
        evals_run += len(outs)

        best_idx = -1
        wave_best = best_score
        for idx_c, sample_c in enumerate(outs):
            sc = _score_rollout(sample_c, ref_traj, cfg)
            if sc < wave_best - 1e-3:
                wave_best = sc
                best_idx = idx_c

        if best_idx >= 0:
            best_score = wave_best
            best_clip = cands[best_idx]
            best_sample = outs[best_idx]
            accepted += 1
        else:
            break

    return SonicILCResult(
        best_clip=best_clip,
        best_payload=best_sample.payload,
        accepted_iters=accepted,
        evals_run=evals_run,
        init_score=init_score,
        best_score=best_score,
        ilc_time_s=time.perf_counter() - t0,
    )
