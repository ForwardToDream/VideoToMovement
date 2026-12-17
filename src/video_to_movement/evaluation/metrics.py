"""Quantitative metrics for smoothness, kinematic feasibility, tracking, and stability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from video_to_movement.common import (
    HumanMotionData,
    RobotConfig,
    RobotTrajectoryData,
    compute_foot_contact_diagnostics,
    quat_wxyz_to_xyzw,
    slice_robot_trajectory,
)


def _highfreq_rms_mm(pos_1d_m: np.ndarray, fps: float, cutoff_hz: float = 2.0) -> float:
    """Compute RMS amplitude (mm) of components strictly above cutoff_hz."""
    n = pos_1d_m.shape[0]
    if n < 8:
        return 0.0
    sig = np.asarray(pos_1d_m, dtype=np.float64) - float(np.mean(pos_1d_m))
    freqs = np.fft.rfftfreq(n, d=1.0 / max(float(fps), 1e-3))
    spec = np.fft.rfft(sig)
    spec[freqs <= cutoff_hz] = 0.0
    hf = np.fft.irfft(spec, n=n)
    return float(np.std(hf) * 1000.0)


def _acc_power_above_hz_ratio(acc: np.ndarray, fps: float, cutoff_hz: float) -> float:
    """Fraction of total acceleration spectral power residing above cutoff_hz."""
    n = acc.shape[0]
    if n < 8:
        return 0.0
    freqs = np.fft.rfftfreq(n, d=1.0 / max(float(fps), 1e-3))
    spec = np.abs(np.fft.rfft(acc, axis=0)) ** 2
    tot = float(np.sum(spec))
    if tot <= 1e-12:
        return 0.0
    return float(np.sum(spec[freqs > cutoff_hz]) / tot)


def compute_vision_metrics(motion: HumanMotionData) -> Dict[str, float]:
    """Compute high-frequency shake & spectral jitter diagnostics on Z-up HumanMotionData."""
    fps = float(motion.fps)
    dt = 1.0 / max(fps, 1e-3)
    if motion.keypoints_3d is not None and motion.keypoints_3d.shape[0] >= 4:
        pts = np.asarray(motion.keypoints_3d, dtype=np.float64)
        pelvis = pts[:, 0, :]
        acc = np.diff(pts, n=2, axis=0) / (dt ** 2)
        jerk = np.diff(pts, n=3, axis=0) / (dt ** 3)
    else:
        pelvis = np.asarray(motion.root_transl, dtype=np.float64)
        acc = np.diff(pelvis, n=2, axis=0) / (dt ** 2) if pelvis.shape[0] >= 3 else np.zeros((1, 3))
        jerk = np.diff(pelvis, n=3, axis=0) / (dt ** 3) if pelvis.shape[0] >= 4 else np.zeros((1, 3))

    return {
        "num_frames": float(pelvis.shape[0]),
        "fps": fps,
        "human_rms_jerk_m_s3": float(np.sqrt(np.mean(jerk ** 2))),
        "pelvis_hf_shake_x_mm": _highfreq_rms_mm(pelvis[:, 0], fps, cutoff_hz=2.0),
        "pelvis_hf_shake_y_mm": _highfreq_rms_mm(pelvis[:, 1], fps, cutoff_hz=2.0),
        "pelvis_hf_shake_z_mm": _highfreq_rms_mm(pelvis[:, 2], fps, cutoff_hz=2.0),
        "human_acc_power_above_4hz_ratio": _acc_power_above_hz_ratio(acc, fps, cutoff_hz=4.0),
    }


def _limit_counts(q, qd, qdd, pos_min, pos_max, vel_max, acc_max):
    return (
        np.count_nonzero((q < pos_min - 1e-4) | (q > pos_max + 1e-4))
        if pos_min is not None and pos_max is not None else 0,
        np.count_nonzero(np.abs(qd) > vel_max + 1e-3) if vel_max is not None else 0,
        np.count_nonzero(np.abs(qdd) > acc_max + 1e-2) if acc_max is not None else 0,
    )


class PhysicsLimitAudit:
    """Accumulate per-joint violations at simulation rate, independent of output FPS."""

    def __init__(self, robot: RobotConfig):
        joints = robot.joints
        self._lo, self._hi = np.asarray([j["pos_limit_rad"] for j in joints]).T
        self._vel = (np.array([j["vel_limit_rad_s"] for j in joints])
                     if all("vel_limit_rad_s" in j for j in joints) else None)
        self._acc = (np.array([j["acc_limit_rad_s2"] for j in joints])
                     if all("acc_limit_rad_s2" in j for j in joints) else None)
        self._last_vel = None
        self._samples = 0
        self._counts = np.zeros(3, dtype=np.int64)

    def observe(self, q: np.ndarray, qd: np.ndarray, dt: float) -> None:
        # One acceleration per integrated step, including across output frame boundaries.
        velocities = qd if self._last_vel is None else np.vstack((self._last_vel, qd))
        qdd = np.diff(velocities, axis=0) / dt
        self._counts += _limit_counts(q, qd, qdd, self._lo, self._hi, self._vel, self._acc)
        self._samples += len(q)
        self._last_vel = qd[-1].copy()

    def rates(self) -> dict[str, float | None]:
        states = self._samples * len(self._lo)
        intervals = max(self._samples - 1, 0) * len(self._lo)
        pos, vel, acc = self._counts.tolist()
        return {
            "joint_limit_violation_rate": pos / states if states else None,
            "vel_limit_violation_rate": vel / states if states and self._vel is not None else None,
            "acc_limit_violation_rate": acc / intervals if intervals and self._acc is not None else None,
        }


def compute_trajectory_metrics(
    traj: RobotTrajectoryData,
    pos_min: np.ndarray | None = None,
    pos_max: np.ndarray | None = None,
    vel_max: np.ndarray | None = None,
    acc_max: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute smoothness (jerk), speed/acc peaks, high-freq power, and limit violations."""
    dt = 1.0 / float(traj.fps)
    q = np.asarray(traj.dof_pos, dtype=np.float64)
    rp = np.asarray(traj.root_pos, dtype=np.float64)
    if traj.dof_vel is not None:
        qd = np.asarray(traj.dof_vel, dtype=np.float64)
    elif q.shape[0] >= 2:
        qd = np.gradient(q, dt, axis=0)
    else:
        qd = np.zeros_like(q)
    if traj.dof_acc is not None:
        qdd = np.asarray(traj.dof_acc, dtype=np.float64)
    elif qd.shape[0] >= 2:
        qdd = np.gradient(qd, dt, axis=0)
    else:
        qdd = np.zeros_like(qd)
    jerk = np.diff(q, n=3, axis=0) / (dt ** 3) if q.shape[0] >= 4 else np.zeros((1, q.shape[1]))

    pos, vel, acc = _limit_counts(q, qd, qdd, pos_min, pos_max, vel_max, acc_max)
    metrics: Dict[str, float] = {
        "num_frames": float(q.shape[0]),
        "fps": float(traj.fps),
        "mean_squared_jerk": float(np.mean(jerk ** 2)),
        "rms_jerk_rad_s3": float(np.sqrt(np.mean(jerk ** 2))),
        "peak_joint_vel_rad_s": float(np.max(np.abs(qd))),
        "peak_joint_acc_rad_s2": float(np.max(np.abs(qdd))),
        "acc_power_above_6hz_ratio": _acc_power_above_hz_ratio(qdd, float(traj.fps), cutoff_hz=6.0),
        "root_hf_shake_x_mm": _highfreq_rms_mm(rp[:, 0], float(traj.fps), cutoff_hz=2.0),
        "joint_limit_violation_rate": pos / q.size,
        "vel_limit_violation_rate": vel / qd.size,
        "acc_limit_violation_rate": acc / qdd.size,
    }
    return metrics


def compute_tracking_and_stability_metrics(
    ref_traj: RobotTrajectoryData,
    sim_root_pos: np.ndarray,
    sim_dof_pos: np.ndarray,
    sim_com_pos: np.ndarray,
    foot_pos_l: np.ndarray,
    foot_pos_r: np.ndarray,
    torque_saturation_rate: float,
    survived_steps: int,
    total_steps: int,
    *,
    sim_foot_contact: np.ndarray | None = None,
) -> dict[str, float | int | str | None]:
    """Compute tracking and support metrics over survived frames, preferring physical contacts."""
    n_total = min(len(ref_traj.dof_pos), len(sim_dof_pos), len(sim_root_pos))
    n_ok = min(max(int(survived_steps), 0), n_total)
    if n_ok > 0:
        dof_rmse: float | None = float(
            np.sqrt(np.mean((sim_dof_pos[:n_ok] - ref_traj.dof_pos[:n_ok]) ** 2))
        )
        root_rmse: float | None = float(
            np.sqrt(np.mean((sim_root_pos[:n_ok] - ref_traj.root_pos[:n_ok]) ** 2))
        )
    else:
        dof_rmse = None
        root_rmse = None

    active_contact_full: np.ndarray | None = None
    contact_source = "none"
    if sim_foot_contact is not None:
        active_contact_full = np.asarray(sim_foot_contact)
        contact_source = "simulation"
    elif ref_traj.foot_contact is not None:
        active_contact_full = np.asarray(ref_traj.foot_contact)
        contact_source = "reference"

    mean_slip: float | None = None
    stance_transitions = 0
    com_dist = np.empty(0)
    chatter_count: int | None = None
    chatter_per_min: float | None = None
    td_slip_p95_m: float | None = None
    worst_05s_slip_m: float | None = None
    top3_slip_times_s: list[float] = []
    if active_contact_full is not None and n_ok > 0:
        if active_contact_full.shape != (len(foot_pos_l), 2):
            raise ValueError(
                f"foot_contact must have shape {(len(foot_pos_l), 2)}, got {active_contact_full.shape}"
            )
        contact = active_contact_full[:n_ok]
        feet = np.stack((foot_pos_l[:n_ok, :2], foot_pos_r[:n_ok, :2]), axis=1)
        stance = np.isfinite(contact) & (contact > 0.5) & np.all(np.isfinite(feet), axis=2)

        if n_ok >= 2:
            transitions = stance[:-1] & stance[1:]
            displacement = np.linalg.norm(np.diff(feet, axis=0), axis=2)
            slip_values = displacement[transitions]
            stance_transitions = int(slip_values.size)
            if stance_transitions > 0:
                mean_slip = float(np.mean(slip_values))
            diag = compute_foot_contact_diagnostics(
                foot_pos_l[:n_ok], foot_pos_r[:n_ok], contact, float(ref_traj.fps)
            )
            chatter_count = int(diag["contact_chatter_count"])
            chatter_per_min = float(diag["contact_chatter_per_min"])
            td_slip_p95_m = float(diag["touchdown_slip_p95_m"])
            worst_05s_slip_m = float(diag["worst_05s_foot_slip_m"])
            top3_slip_times_s = list(diag["top3_slip_times_s"])

        com_xy = sim_com_pos[:n_ok, :2]
        supported = np.any(stance, axis=1) & np.all(np.isfinite(com_xy), axis=1)
        labelled_feet = stance[supported]
        planted = np.where(labelled_feet[:, :, None], feet[supported], 0.0)
        support_mid = planted.sum(axis=1) / labelled_feet.sum(axis=1, keepdims=True)
        com_dist = np.linalg.norm(com_xy[supported] - support_mid, axis=1)

    contact_agreement: float | None = None
    sim_contact_ratio: float | None = None
    if sim_foot_contact is not None and n_ok > 0:
        sim_c = np.asarray(sim_foot_contact)[:n_ok]
        sim_bin = np.isfinite(sim_c) & (sim_c > 0.5)
        sim_contact_ratio = float(np.mean(np.any(sim_bin, axis=1)))
        if ref_traj.foot_contact is not None:
            ref_c = np.asarray(ref_traj.foot_contact)[:n_ok]
            valid = np.isfinite(sim_c) & np.isfinite(ref_c)
            if np.any(valid):
                contact_agreement = float(np.mean((sim_c[valid] > 0.5) == (ref_c[valid] > 0.5)))

    return {
        "dof_tracking_rmse_rad": dof_rmse,
        "root_tracking_rmse_m": root_rmse,
        "mean_foot_slip_per_step_m": mean_slip,
        "touchdown_slip_p95_m": td_slip_p95_m,
        "worst_05s_foot_slip_m": worst_05s_slip_m,
        "contact_chatter_count": chatter_count,
        "contact_chatter_per_min": chatter_per_min,
        "top3_slip_times_s": top3_slip_times_s,
        "stance_transition_count": stance_transitions,
        "mean_com_to_support_dist_m": float(np.mean(com_dist)) if com_dist.size else None,
        "max_com_to_support_dist_m": float(np.max(com_dist)) if com_dist.size else None,
        "support_frame_count": int(com_dist.size),
        "foot_contact_source": contact_source,
        "sim_foot_contact_ratio": sim_contact_ratio,
        "foot_contact_agreement_rate": contact_agreement,
        "torque_saturation_rate": float(torque_saturation_rate),
        "survived_steps": float(survived_steps),
        "total_steps": float(total_steps),
        "episode_survival_ratio": float(survived_steps / max(total_steps, 1)),
    }


def compute_rl_execution_metrics(
    *,
    ref_traj: RobotTrajectoryData,
    sim_root_pos: np.ndarray,
    sim_root_rot_xyzw: np.ndarray,
    sim_dof_pos: np.ndarray,
    sim_dof_vel: np.ndarray,
    sim_com_pos: np.ndarray,
    foot_pos_l: np.ndarray,
    foot_pos_r: np.ndarray,
    torque_saturation_rate: float,
    survived_steps: int,
    total_steps: int,
    fell_at_step: int | None,
    joint_groups: Sequence[str],
    physics_audit: PhysicsLimitAudit | None = None,
    sim_foot_contact: np.ndarray | None = None,
    ref_foot_pos_l: np.ndarray | None = None,
    ref_foot_pos_r: np.ndarray | None = None,
    actions: np.ndarray | Sequence[np.ndarray] | None = None,
    pos_min: np.ndarray | None = None,
    pos_max: np.ndarray | None = None,
    vel_max: np.ndarray | None = None,
    acc_max: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all RL tracking, smoothness, action-rate, and stability metrics strictly over survived frames."""
    tracking = compute_tracking_and_stability_metrics(
        ref_traj=ref_traj,
        sim_root_pos=sim_root_pos,
        sim_dof_pos=sim_dof_pos,
        sim_com_pos=sim_com_pos,
        foot_pos_l=foot_pos_l,
        foot_pos_r=foot_pos_r,
        torque_saturation_rate=torque_saturation_rate,
        survived_steps=survived_steps,
        total_steps=total_steps,
        sim_foot_contact=sim_foot_contact,
    )
    fps = float(ref_traj.fps)
    n_ok = min(max(int(survived_steps), 0), len(ref_traj.dof_pos), len(sim_dof_pos))
    survived_s = (
        max((n_ok - 1) / fps, 0.0)
        if fell_at_step is not None
        else max((int(total_steps) - 1) / fps, 0.0)
    )
    upper_idx = [i for i, grp in enumerate(joint_groups) if grp in {"waist", "left_arm", "right_arm"}]
    leg_idx = [i for i, grp in enumerate(joint_groups) if grp in {"left_leg", "right_leg"}]

    if n_ok > 0:
        q_err = sim_dof_pos[:n_ok] - ref_traj.dof_pos[:n_ok]
        root_err = np.linalg.norm(sim_root_pos[:n_ok] - ref_traj.root_pos[:n_ok], axis=-1)
        dof_rmse = tracking["dof_tracking_rmse_rad"]
        upper_rmse: float | None = (
            float(np.sqrt(np.mean(q_err[:, upper_idx] ** 2)))
            if upper_idx
            else (float(dof_rmse) if dof_rmse is not None else None)
        )
        leg_rmse: float | None = (
            float(np.sqrt(np.mean(q_err[:, leg_idx] ** 2)))
            if leg_idx
            else (float(dof_rmse) if dof_rmse is not None else None)
        )
        root_pos_err: float | None = float(np.mean(root_err))
        final_root_xy_err: float | None = float(
            np.linalg.norm(sim_root_pos[n_ok - 1, :2] - ref_traj.root_pos[n_ok - 1, :2])
        )
        ref_q = (
            ref_traj.root_rot[:n_ok]
            if ref_traj.quat_order == "xyzw"
            else quat_wxyz_to_xyzw(ref_traj.root_rot[:n_ok])
        )
        sim_q = np.asarray(sim_root_rot_xyzw[:n_ok], dtype=np.float64)
        ref_q = np.asarray(ref_q, dtype=np.float64)
        sim_q = sim_q / np.maximum(np.linalg.norm(sim_q, axis=-1, keepdims=True), 1e-12)
        ref_q = ref_q / np.maximum(np.linalg.norm(ref_q, axis=-1, keepdims=True), 1e-12)
        dots = np.clip(np.abs(np.sum(sim_q * ref_q, axis=-1)), 0.0, 1.0)
        root_ori_err_deg: float | None = float(np.mean(np.rad2deg(2.0 * np.arccos(dots))))
        exec_traj = RobotTrajectoryData(
            robot_name=ref_traj.robot_name,
            fps=fps,
            root_pos=sim_root_pos[:n_ok],
            root_rot=sim_root_rot_xyzw[:n_ok],
            dof_pos=sim_dof_pos[:n_ok],
            joint_names=list(ref_traj.joint_names),
            quat_order="xyzw",
            dof_vel=sim_dof_vel[:n_ok],
        )
        smooth = compute_trajectory_metrics(
            exec_traj, pos_min=pos_min, pos_max=pos_max, vel_max=vel_max, acc_max=acc_max,
        )
        ref_smooth = compute_trajectory_metrics(slice_robot_trajectory(ref_traj, 0, n_ok))
        rms_jerk: float | None = float(smooth["rms_jerk_rad_s3"])
        ref_rms_jerk: float | None = float(ref_smooth["rms_jerk_rad_s3"])
        acc_gt6: float | None = float(smooth["acc_power_above_6hz_ratio"])
        ref_acc_gt6: float | None = float(ref_smooth["acc_power_above_6hz_ratio"])
        rates = physics_audit.rates() if physics_audit is not None else {
            "joint_limit_violation_rate": smooth["joint_limit_violation_rate"]
            if pos_min is not None and pos_max is not None else None,
            "vel_limit_violation_rate": smooth["vel_limit_violation_rate"] if vel_max is not None else None,
            "acc_limit_violation_rate": smooth["acc_limit_violation_rate"] if acc_max is not None else None,
        }
        dt = 1.0 / fps
        td_leg_jerk_p95: float | None = 0.0
        worst_05s_leg_jerk: float | None = 0.0
        if n_ok >= 4:
            jerk = np.diff(sim_dof_pos[:n_ok], n=3, axis=0) / (dt**3)
            leg_jerk = float(np.sqrt(np.mean(jerk[:, leg_idx] ** 2))) if leg_idx else 0.0
            upper_jerk = float(np.sqrt(np.mean(jerk[:, upper_idx] ** 2))) if upper_idx else 0.0
            if leg_idx:
                leg_jerk_step = np.sqrt(np.mean(jerk[:, leg_idx] ** 2, axis=1))
                w05 = min(len(leg_jerk_step), max(1, int(round(0.5 * fps))))
                csum_j = np.concatenate(([0.0], np.cumsum(leg_jerk_step)))
                worst_05s_leg_jerk = float(np.max((csum_j[w05:] - csum_j[:-w05]) / float(w05)))
                active_c = (
                    np.asarray(sim_foot_contact)[:n_ok]
                    if sim_foot_contact is not None
                    else (
                        np.asarray(ref_traj.foot_contact)[:n_ok]
                        if ref_traj.foot_contact is not None
                        else None
                    )
                )
                if active_c is not None:
                    td_mask = compute_foot_contact_diagnostics(
                        foot_pos_l[:n_ok], foot_pos_r[:n_ok], active_c, fps
                    )["touchdown_mask"]
                    td_slice = td_mask[: len(leg_jerk_step)]
                    if np.any(td_slice):
                        td_leg_jerk_p95 = float(np.percentile(leg_jerk_step[td_slice], 95.0))
        else:
            leg_jerk, upper_jerk = 0.0, 0.0
    else:
        upper_rmse = leg_rmse = root_pos_err = final_root_xy_err = root_ori_err_deg = None
        rms_jerk = ref_rms_jerk = acc_gt6 = ref_acc_gt6 = None
        rates = {
            "joint_limit_violation_rate": None,
            "vel_limit_violation_rate": None,
            "acc_limit_violation_rate": None,
        }
        leg_jerk = upper_jerk = td_leg_jerk_p95 = worst_05s_leg_jerk = None

    action_da_rms: float | None = None
    if actions is not None:
        act_arr = np.asarray(actions, dtype=np.float64)
        # With frame 0 = initial state, survived frames [0..n_ok-1] span n_ok-1 policy transitions.
        n_act_ok = min(len(act_arr), max(n_ok - 1, 0))
        if n_ok > 0:
            action_da_rms = (
                float(np.sqrt(np.mean(np.diff(act_arr[:n_act_ok], axis=0) ** 2)))
                if n_act_ok >= 2
                else 0.0
            )

    ref_skating_ratio: float | None = None
    if (
        n_ok >= 2
        and ref_foot_pos_l is not None
        and ref_foot_pos_r is not None
        and ref_traj.foot_contact is not None
    ):
        rc = np.asarray(ref_traj.foot_contact[:n_ok], dtype=np.float64) > 0.5
        rf = np.stack(
            (
                np.asarray(ref_foot_pos_l[:n_ok, :2], dtype=np.float64),
                np.asarray(ref_foot_pos_r[:n_ok, :2], dtype=np.float64),
            ),
            axis=1,
        )
        rv = np.linalg.norm(np.gradient(rf, 1.0 / max(fps, 1.0), axis=0), axis=2)
        if np.any(rc):
            ref_skating_ratio = float(np.mean(rv[rc] > 0.20))

    return {
        **tracking,
        "ref_stance_skating_ratio": ref_skating_ratio,
        "survived_s": float(survived_s),
        "completed": fell_at_step is None,
        "fell_at_step": fell_at_step,
        "upper_body_dof_rmse_rad": upper_rmse,
        "leg_dof_rmse_rad": leg_rmse,
        "root_pos_err_m": root_pos_err,
        "final_root_xy_err_m": final_root_xy_err,
        "root_ori_err_deg": root_ori_err_deg,
        "rms_jerk_rad_s3": rms_jerk,
        "ref_rms_jerk_rad_s3": ref_rms_jerk,
        "leg_rms_jerk_rad_s3": leg_jerk,
        "touchdown_leg_jerk_p95_rad_s3": td_leg_jerk_p95,
        "worst_05s_leg_jerk_rad_s3": worst_05s_leg_jerk,
        "upper_rms_jerk_rad_s3": upper_jerk,
        "acc_power_above_6hz_ratio": acc_gt6,
        "ref_acc_power_above_6hz_ratio": ref_acc_gt6,
        **rates,
        "action_da_rms": action_da_rms,
    }


def save_evaluation_report(report: Dict[str, Any], path: str | Path) -> Path:
    """Persist structured evaluation metrics report as JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path
