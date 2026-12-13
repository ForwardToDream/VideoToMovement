"""Formal native CPU MuJoCo 4-dimension RL policy evaluation and automatic run ledger."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from video_to_movement.common import (
    RobotTrajectoryData,
    load_human_motion,
    load_robot_config,
    load_robot_trajectory,
    save_robot_trajectory,
)
from video_to_movement.control import RLMotionTrackingController, load_control_config
from video_to_movement.evaluation import (
    compute_motion_fidelity,
    compute_tracking_and_stability_metrics,
    compute_trajectory_metrics,
)
from video_to_movement.simulation import run_physics_rollout

DEFAULT_ROBOT_CONFIG = Path("config/robots/roban_s17/robot_roban_s17.yaml")
DEFAULT_CONTROL_CONFIG = Path("config/robots/roban_s17/control_roban_s17.yaml")


def _slice_traj(traj: RobotTrajectoryData, start: int, length: int) -> RobotTrajectoryData:
    end = start + length
    return replace(
        traj,
        root_pos=traj.root_pos[start:end],
        root_rot=traj.root_rot[start:end],
        dof_pos=traj.dof_pos[start:end],
        dof_vel=traj.dof_vel[start:end] if traj.dof_vel is not None else None,
        foot_contact=traj.foot_contact[start:end] if traj.foot_contact is not None else None,
    )


def _mean_finite(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(valid)) if valid else None


def _round_opt(value: Any, ndigits: int, scale: float = 1.0) -> float | None:
    if value is None:
        return None
    val = float(value)
    return round(val * scale, ndigits) if np.isfinite(val) else None


def _rollout_eval(
    ctrl: RLMotionTrackingController,
    ctrl_cfg,
    robot_cfg,
    traj: RobotTrajectoryData,
    *,
    out_dir: Path | None = None,
    render_video: bool = False,
):
    ctrl.reset(traj)
    actions: list[np.ndarray] = []

    def _state_ctrl_fn(qpos, qvel, frame_idx, update_policy=True):
        tau, sat = ctrl.compute_torques_from_state(
            qpos, qvel, frame_idx, update_policy=update_policy
        )
        if update_policy:
            actions.append(ctrl.last_action)
        return tau, sat

    foot_bodies = (
        robot_cfg.pose_landmarks.ankles
        if robot_cfg.pose_landmarks is not None
        else ("leg_l6_link", "leg_r6_link")
    )
    res = run_physics_rollout(
        traj,
        ctrl_cfg.mjcf_xml,
        state_ctrl_fn=_state_ctrl_fn,
        sim_dt=ctrl_cfg.sim_dt,
        control_dt=ctrl_cfg.control_dt,
        policy_dt=1.0 / ctrl.control_freq_hz,
        fall_min_base_height_m=ctrl_cfg.fall_min_base_height_m,
        fall_max_roll_pitch_rad=ctrl_cfg.fall_max_roll_pitch_rad,
        output_dir=out_dir,
        render_preview=out_dir is not None,
        render_video=render_video,
        mode="physics_rl",
        artifact_prefix="sim_physics_rl",
        init_qvel_from_traj=True,
        foot_bodies=foot_bodies,
    )
    survived_s = (
        (res.survived_steps - 1) / traj.fps
        if res.fell_at_step is not None
        else (res.total_steps - 1) / traj.fps
    )
    n_ok = min(max(int(res.survived_steps), 0), len(traj.dof_pos), len(res.sim_dof_pos))
    upper_idx = [
        i
        for i, j in enumerate(robot_cfg.joints)
        if j.get("group") in {"waist", "left_arm", "right_arm"}
    ]
    leg_idx = [
        i
        for i, j in enumerate(robot_cfg.joints)
        if j.get("group") in {"left_leg", "right_leg"}
    ]
    metrics = compute_tracking_and_stability_metrics(
        ref_traj=traj,
        sim_root_pos=res.sim_root_pos,
        sim_dof_pos=res.sim_dof_pos,
        sim_com_pos=res.sim_com_pos,
        foot_pos_l=res.foot_pos_l,
        foot_pos_r=res.foot_pos_r,
        torque_saturation_rate=res.torque_saturation_rate,
        survived_steps=res.survived_steps,
        total_steps=res.total_steps,
    )

    if n_ok > 0:
        q_err = res.sim_dof_pos[:n_ok] - traj.dof_pos[:n_ok]
        root_err = np.linalg.norm(res.sim_root_pos[:n_ok] - traj.root_pos[:n_ok], axis=-1)
        joint_rmse: float | None = float(np.sqrt(np.mean(q_err**2)))
        upper_rmse: float | None = (
            float(np.sqrt(np.mean(q_err[:, upper_idx] ** 2))) if upper_idx else joint_rmse
        )
        leg_rmse: float | None = (
            float(np.sqrt(np.mean(q_err[:, leg_idx] ** 2))) if leg_idx else joint_rmse
        )
        root_pos_err: float | None = float(np.mean(root_err))
        exec_traj = RobotTrajectoryData(
            robot_name=ctrl_cfg.robot,
            fps=float(res.fps),
            root_pos=res.sim_root_pos[:n_ok],
            root_rot=res.sim_root_rot_xyzw[:n_ok],
            dof_pos=res.sim_dof_pos[:n_ok],
            joint_names=list(traj.joint_names),
            quat_order="xyzw",
            dof_vel=res.sim_dof_vel[:n_ok],
        )
        smooth = compute_trajectory_metrics(exec_traj)
        ref_smooth = compute_trajectory_metrics(_slice_traj(traj, 0, n_ok))
        rms_jerk: float | None = float(smooth["rms_jerk_rad_s3"])
        ref_rms_jerk: float | None = float(ref_smooth["rms_jerk_rad_s3"])
        acc_gt6: float | None = float(smooth["acc_power_above_6hz_ratio"])
        ref_acc_gt6: float | None = float(ref_smooth["acc_power_above_6hz_ratio"])
    else:
        joint_rmse = upper_rmse = leg_rmse = root_pos_err = None
        rms_jerk = ref_rms_jerk = acc_gt6 = ref_acc_gt6 = None

    act_arr = np.asarray(actions, dtype=np.float64)
    action_da_rms = (
        float(np.sqrt(np.mean(np.diff(act_arr, axis=0) ** 2)))
        if len(act_arr) >= 2
        else 0.0
    )

    dt = 1.0 / float(res.fps)
    if n_ok >= 4:
        jerk = np.diff(res.sim_dof_pos[:n_ok], n=3, axis=0) / (dt**3)
        leg_jerk = float(np.sqrt(np.mean(jerk[:, leg_idx] ** 2))) if leg_idx else 0.0
        upper_jerk = float(np.sqrt(np.mean(jerk[:, upper_idx] ** 2))) if upper_idx else 0.0
    else:
        leg_jerk, upper_jerk = 0.0, 0.0

    slip_val = metrics.get("mean_foot_slip_per_step_m")
    return res, {
        "survived_s": float(max(survived_s, 0.0)),
        "completed": res.fell_at_step is None,
        "episode_survival_ratio": float(metrics["episode_survival_ratio"]),
        "joint_rmse_rad": joint_rmse,
        "upper_body_rmse_rad": upper_rmse,
        "leg_rmse_rad": leg_rmse,
        "root_pos_err_m": root_pos_err,
        "rms_jerk_rad_s3": rms_jerk,
        "ref_rms_jerk_rad_s3": ref_rms_jerk,
        "leg_rms_jerk_rad_s3": leg_jerk,
        "upper_rms_jerk_rad_s3": upper_jerk,
        "acc_power_above_6hz_ratio": acc_gt6,
        "ref_acc_power_above_6hz_ratio": ref_acc_gt6,
        "action_da_rms": action_da_rms,
        "mean_foot_slip_per_step_m": float(slip_val) if slip_val is not None else None,
        "torque_saturation_rate": float(res.torque_saturation_rate),
    }


def _evaluate_clip_full(
    ctrl: RLMotionTrackingController,
    ctrl_cfg,
    robot_cfg,
    robot_cfg_path: Path,
    row: dict[str, Any],
    out_clip: Path,
) -> dict[str, Any]:
    clip_dir = Path(row["run_dir"])
    traj = load_robot_trajectory(clip_dir / "trajectory_opt/optimized.pkl")
    t_len = len(traj.root_pos)
    res, stats = _rollout_eval(ctrl, ctrl_cfg, robot_cfg, traj, out_dir=out_clip)
    executed = RobotTrajectoryData(
        robot_name=ctrl_cfg.robot,
        fps=float(res.fps),
        root_pos=res.sim_root_pos,
        root_rot=res.sim_root_rot_xyzw,
        dof_pos=res.sim_dof_pos,
        joint_names=list(traj.joint_names),
        quat_order="xyzw",
        dof_vel=res.sim_dof_vel,
        foot_contact=traj.foot_contact,
    )
    save_robot_trajectory(executed, out_clip / "rl_executed.npz")
    vision_path = clip_dir / "vision/motion.npz"
    if vision_path.is_file():
        human = load_human_motion(vision_path)
        fid = compute_motion_fidelity(human, None, executed, robot_cfg_path)
        if fid.get("status") == "measured":
            opt = fid["optimized"]
            fl = ((opt.get("left") or {}).get("forearm_direction_error_deg") or {}).get("mean")
            fr = ((opt.get("right") or {}).get("forearm_direction_error_deg") or {}).get("mean")
            stats["forearm_err_l_deg"] = float(fl) if fl is not None else None
            stats["forearm_err_r_deg"] = float(fr) if fr is not None else None
            stats["human_to_rl_execution"] = opt
    return {"clip": row["clip"], "duration_s": (t_len - 1) / traj.fps, **stats}


def evaluate_rl_run_cpu(
    run_dir: str | Path,
    *,
    robot_cfg_path: str | Path = DEFAULT_ROBOT_CONFIG,
    control_cfg_path: str | Path = DEFAULT_CONTROL_CONFIG,
    full_clips: bool = False,
    include_train: Sequence[str] = (),
    window_s: float = 3.0,
    windows_per_clip: int = 5,
    update_ledger: bool = True,
) -> dict[str, Any]:
    """Evaluate a trained ONNX RL policy in native CPU MuJoCo across all 4 quality dimensions."""
    run = Path(run_dir).resolve()
    robot_path = Path(robot_cfg_path)
    meta = json.loads((run / "input.json").read_text(encoding="utf-8"))
    batch = json.loads(Path(meta["batch"]).read_text(encoding="utf-8"))
    robot_cfg = load_robot_config(robot_path)
    ctrl_cfg = load_control_config(control_cfg_path, robot_path)
    ctrl = RLMotionTrackingController.from_checkpoint(run / "policy.onnx", ctrl_cfg)

    succeeded_runs = [r for r in batch["runs"] if r.get("status") == "succeeded"]
    test_runs = [r for r in succeeded_runs if meta["split"].get(r["clip"]) == "test"]
    windows: list[dict[str, Any]] = []
    full: list[dict[str, Any]] = []
    for row in test_runs:
        clip_dir = Path(row["run_dir"])
        traj = load_robot_trajectory(clip_dir / "trajectory_opt/optimized.pkl")
        t_len = len(traj.root_pos)
        win_steps = min(round(window_s * traj.fps), t_len - 1)
        for start in np.unique(np.linspace(0, t_len - 1 - win_steps, windows_per_clip, dtype=int)):
            sub = _slice_traj(traj, int(start), win_steps + 1)
            _, stats = _rollout_eval(ctrl, ctrl_cfg, robot_cfg, sub)
            windows.append({"clip": row["clip"], "start": int(start), **stats})
        if full_clips:
            out_clip = run / "cpu_mujoco" / row["clip"]
            full.append(_evaluate_clip_full(ctrl, ctrl_cfg, robot_cfg, robot_path, row, out_clip))

    train_full: list[dict[str, Any]] = []
    if include_train:
        wanted = set(include_train)
        for row in succeeded_runs:
            if row["clip"] in wanted:
                out_clip = run / "cpu_mujoco_train" / row["clip"]
                train_full.append(
                    _evaluate_clip_full(ctrl, ctrl_cfg, robot_cfg, robot_path, row, out_clip)
                )

    result: dict[str, Any] = {
        "policy": str(run / "policy.onnx"),
        "actor_obs": ctrl.meta.actor_obs,
        "history_length": ctrl.meta.history_length,
        "mean_s": _mean_finite([w["survived_s"] for w in windows]) or 0.0,
        "success": sum(1 for w in windows if w["completed"]),
        "total_windows": len(windows),
        "mean_joint_rmse_rad": _mean_finite([w["joint_rmse_rad"] for w in windows]),
        "mean_upper_body_rmse_rad": _mean_finite([w["upper_body_rmse_rad"] for w in windows]),
        "mean_root_pos_err_m": _mean_finite([w["root_pos_err_m"] for w in windows]),
        "mean_rms_jerk_rad_s3": _mean_finite([w["rms_jerk_rad_s3"] for w in windows]),
        "mean_acc_power_above_6hz_ratio": _mean_finite(
            [w["acc_power_above_6hz_ratio"] for w in windows]
        ),
        "mean_action_da_rms": _mean_finite([w["action_da_rms"] for w in windows]),
        "mean_foot_slip_per_step_m": _mean_finite(
            [w["mean_foot_slip_per_step_m"] for w in windows]
        ),
        "mean_torque_saturation_rate": _mean_finite(
            [w["torque_saturation_rate"] for w in windows]
        ),
        "windows": windows,
        "full": full,
        "train_full": train_full,
    }
    (run / "cpu_mujoco_test.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    if update_ledger:
        collect_rl_runs_ledger(run.parent)
    return result


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _extract_forearm_deg(row: dict[str, Any]) -> tuple[float | None, float | None]:
    opt = row.get("human_to_rl_execution") or {}
    left = ((opt.get("left") or {}).get("forearm_direction_error_deg") or {}).get("mean")
    right = ((opt.get("right") or {}).get("forearm_direction_error_deg") or {}).get("mean")
    if left is not None and right is not None:
        return float(left), float(right)
    fl, fr = row.get("forearm_err_l_deg"), row.get("forearm_err_r_deg")
    return (float(fl) if fl is not None else None), (float(fr) if fr is not None else None)


def _summarize_clip(row: dict[str, Any]) -> dict[str, Any]:
    fl, fr = _extract_forearm_deg(row)
    return {
        "duration_s": _round_opt(row.get("duration_s"), 2),
        "survived_s": _round_opt(row.get("survived_s"), 2),
        "completed": bool(row["completed"]),
        "survival_ratio": _round_opt(row.get("episode_survival_ratio"), 4),
        "joint_rmse_rad": _round_opt(row.get("joint_rmse_rad"), 4),
        "upper_body_rmse_rad": _round_opt(row.get("upper_body_rmse_rad"), 4),
        "leg_rmse_rad": _round_opt(row.get("leg_rmse_rad"), 4),
        "root_pos_err_m": _round_opt(row.get("root_pos_err_m"), 4),
        "rms_jerk_rad_s3": _round_opt(row.get("rms_jerk_rad_s3"), 1),
        "ref_rms_jerk_rad_s3": _round_opt(row.get("ref_rms_jerk_rad_s3"), 1),
        "leg_rms_jerk_rad_s3": _round_opt(row.get("leg_rms_jerk_rad_s3"), 1),
        "upper_rms_jerk_rad_s3": _round_opt(row.get("upper_rms_jerk_rad_s3"), 1),
        "acc_power_above_6hz_ratio": _round_opt(row.get("acc_power_above_6hz_ratio"), 4),
        "action_da_rms": _round_opt(row.get("action_da_rms"), 4),
        "foot_slip_mm": _round_opt(row.get("mean_foot_slip_per_step_m"), 2, scale=1000.0),
        "torque_saturation_rate": _round_opt(row.get("torque_saturation_rate"), 5),
        "forearm_err_l_deg": _round_opt(fl, 2),
        "forearm_err_r_deg": _round_opt(fr, 2),
    }


def _collect_single_run(run_dir: Path) -> dict[str, Any] | None:
    completed_path = run_dir / "completed.json"
    completed = _load_json(completed_path)
    if not completed:
        return None
    inp = _load_json(run_dir / "input.json")
    pmeta = _load_json(run_dir / "policy_meta.json")
    gpu = _load_json(run_dir / "test.json")
    cpu = _load_json(run_dir / "cpu_mujoco_test.json")

    runner_cfg = inp.get("runner_cfg") or {}
    rewards = inp.get("reward_terms") or {}
    kp_xml = inp.get("kp_xml") or pmeta.get("kp_xml") or []
    kd_xml = inp.get("kd_xml") or pmeta.get("kd_xml") or []
    joint_names = pmeta.get("joint_names") or []
    pd_gains = {
        name: {"kp": float(kp_xml[i]), "kd": float(kd_xml[i])}
        for i, name in enumerate(joint_names)
        if i < len(kp_xml) and i < len(kd_xml)
    }
    action_scale = inp.get("action_scale") or {
        name: float(pmeta["action_scale"][i])
        for i, name in enumerate(joint_names)
        if i < len(pmeta.get("action_scale") or [])
    }
    full_clips = {
        str(row["clip"]): _summarize_clip(row)
        for row in list(cpu.get("full") or []) + list(cpu.get("train_full") or [])
    }
    mtime_iso = datetime.fromtimestamp(completed_path.stat().st_mtime, tz=timezone.utc).isoformat()
    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "completed_at_utc": mtime_iso,
        "config": {
            "robot": inp.get("robot") or pmeta.get("robot"),
            "iterations": int(completed.get("iterations", runner_cfg.get("max_iterations", 0))),
            "transitions": int(completed.get("transitions", 0)),
            "num_envs": int(inp.get("num_envs", 0)),
            "horizon": int((runner_cfg.get("policy") or {}).get("horizon", 0)),
            "actor_obs": str(runner_cfg.get("actor_obs", pmeta.get("actor_obs", ""))),
            "history_length": int(runner_cfg.get("history_length", pmeta.get("history_length", 0))),
            "actor_hidden_dims": list(runner_cfg.get("actor_hidden_dims") or []),
            "dynamics_hidden_dims": list(runner_cfg.get("dynamics_hidden_dims") or []),
            "train_clips_s": dict(inp.get("train_clips_s") or {}),
            "seed": int(inp.get("seed", 42)),
            "gpu": inp.get("gpu"),
            "peak_vram_gb": round(float(completed.get("peak_torch_bytes", 0)) / (1024**3), 3),
            "reward_terms": rewards,
            "pd_gains": pd_gains,
            "action_scale": action_scale,
        },
        "gpu_eval_windows": {
            "success": gpu.get("success"),
            "total": gpu.get("total_windows"),
            "mean_s": _round_opt(gpu.get("mean_s"), 3),
            "joint_rmse_rad": _round_opt(gpu.get("mean_joint_rmse_rad"), 4),
            "anchor_pos_err_m": _round_opt(gpu.get("mean_anchor_pos_err_m"), 4),
        },
        "cpu_eval_windows": {
            "success": cpu.get("success"),
            "total": cpu.get("total_windows"),
            "mean_s": _round_opt(cpu.get("mean_s"), 3),
            "joint_rmse_rad": _round_opt(cpu.get("mean_joint_rmse_rad"), 4),
            "upper_body_rmse_rad": _round_opt(cpu.get("mean_upper_body_rmse_rad"), 4),
            "rms_jerk_rad_s3": _round_opt(cpu.get("mean_rms_jerk_rad_s3"), 1),
            "acc_power_above_6hz_ratio": _round_opt(cpu.get("mean_acc_power_above_6hz_ratio"), 4),
            "action_da_rms": _round_opt(cpu.get("mean_action_da_rms"), 4),
            "foot_slip_mm": _round_opt(cpu.get("mean_foot_slip_per_step_m"), 2, scale=1000.0),
            "torque_saturation_rate": _round_opt(cpu.get("mean_torque_saturation_rate"), 5),
        },
        "cpu_eval_full_clips": full_clips,
    }


_LEDGER_BASE_COLUMNS: tuple[str, ...] = (
    "run_name",
    "completed_at_utc",
    "robot",
    "iterations",
    "horizon",
    "num_envs",
    "action_rate_l2",
    "body_pos_w",
    "body_ori_w",
    "gpu_win_ok",
    "gpu_win_s",
    "gpu_win_jrmse",
    "cpu_win_ok",
    "cpu_win_s",
    "cpu_win_jrmse",
    "cpu_win_uprmse",
    "cpu_win_jerk",
    "cpu_win_gt6hz",
    "cpu_win_da",
    "cpu_win_slip_mm",
)


def _unique_clip_prefixes(clips: Sequence[str]) -> dict[str, str]:
    used: set[str] = set()
    mapping: dict[str, str] = {}
    for clip in clips:
        base = clip.replace("-", "_")
        prefix = base
        idx = 2
        while prefix in used:
            prefix = f"{base}_{idx}"
            idx += 1
        used.add(prefix)
        mapping[clip] = prefix
    return mapping


def collect_rl_runs_ledger(
    runs_root: str | Path,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path, int]:
    """Scan all completed RL training runs under runs_root and export JSON + CSV ledgers."""
    root = Path(runs_root)
    target_dir = Path(out_dir) if out_dir is not None else root
    records: list[dict[str, Any]] = []
    if root.is_dir():
        for run_dir in sorted(root.iterdir()):
            if run_dir.is_dir():
                rec = _collect_single_run(run_dir)
                if rec is not None:
                    records.append(rec)

    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "results_ledger.json"
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Dynamically collect every evaluated clip across runs (dataset-agnostic).
    all_clips = sorted({clip for rec in records for clip in rec["cpu_eval_full_clips"]})
    clip_prefixes = _unique_clip_prefixes(all_clips)
    rows: list[dict[str, Any]] = []
    for rec in records:
        cfg = rec["config"]
        rew = cfg["reward_terms"]
        gpu = rec["gpu_eval_windows"]
        cpu = rec["cpu_eval_windows"]
        flat: dict[str, Any] = {
            "run_name": rec["run_name"],
            "completed_at_utc": rec["completed_at_utc"],
            "robot": cfg["robot"],
            "iterations": cfg["iterations"],
            "horizon": cfg["horizon"],
            "num_envs": cfg["num_envs"],
            "action_rate_l2": (rew.get("action_rate_l2") or {}).get("weight"),
            "body_pos_w": (rew.get("motion_body_pos") or {}).get("weight"),
            "body_ori_w": (rew.get("motion_body_ori") or {}).get("weight"),
            "gpu_win_ok": gpu.get("success"),
            "gpu_win_s": gpu.get("mean_s"),
            "gpu_win_jrmse": gpu.get("joint_rmse_rad"),
            "cpu_win_ok": cpu.get("success"),
            "cpu_win_s": cpu.get("mean_s"),
            "cpu_win_jrmse": cpu.get("joint_rmse_rad"),
            "cpu_win_uprmse": cpu.get("upper_body_rmse_rad"),
            "cpu_win_jerk": cpu.get("rms_jerk_rad_s3"),
            "cpu_win_gt6hz": cpu.get("acc_power_above_6hz_ratio"),
            "cpu_win_da": cpu.get("action_da_rms"),
            "cpu_win_slip_mm": cpu.get("foot_slip_mm"),
        }
        for clip in all_clips:
            c = rec["cpu_eval_full_clips"].get(clip) or {}
            p = clip_prefixes[clip]
            flat[f"{p}_ok"] = c.get("completed")
            flat[f"{p}_surv_s"] = c.get("survived_s")
            flat[f"{p}_jrmse"] = c.get("joint_rmse_rad")
            flat[f"{p}_uprmse"] = c.get("upper_body_rmse_rad")
            flat[f"{p}_jerk"] = c.get("rms_jerk_rad_s3")
            flat[f"{p}_gt6hz"] = c.get("acc_power_above_6hz_ratio")
            flat[f"{p}_slip_mm"] = c.get("foot_slip_mm")
            flat[f"{p}_fa_l_deg"] = c.get("forearm_err_l_deg")
            flat[f"{p}_fa_r_deg"] = c.get("forearm_err_r_deg")
        rows.append(flat)

    csv_path = target_dir / "results_ledger.csv"
    fieldnames = list(rows[0].keys()) if rows else list(_LEDGER_BASE_COLUMNS)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path, len(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RL tracking runs in native CPU MuJoCo and maintain JSON/CSV ledgers."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate one RL run in native CPU MuJoCo.")
    p_eval.add_argument("run", type=Path, help="SuperMimic run directory containing policy.onnx")
    p_eval.add_argument("--robot-config", type=Path, default=DEFAULT_ROBOT_CONFIG)
    p_eval.add_argument("--control-config", type=Path, default=DEFAULT_CONTROL_CONFIG)
    p_eval.add_argument("--full-clips", action="store_true")
    p_eval.add_argument("--include-train", nargs="*", default=())
    p_eval.add_argument("--no-ledger", action="store_true")

    p_ledger = sub.add_parser("ledger", help="Aggregate all runs under a directory into JSON/CSV.")
    p_ledger.add_argument("runs_root", type=Path, help="Parent directory containing RL run folders")
    p_ledger.add_argument("--out-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "eval":
        res = evaluate_rl_run_cpu(
            args.run,
            robot_cfg_path=args.robot_config,
            control_cfg_path=args.control_config,
            full_clips=args.full_clips,
            include_train=args.include_train,
            update_ledger=not args.no_ledger,
        )
        def _fmt(val: float | None, fmt: str, scale: float = 1.0) -> str:
            return format(val * scale, fmt) if val is not None else "n/a"

        print(
            f"WINDOWS: {res['success']}/{res['total_windows']} mean_s={res['mean_s']:.2f} "
            f"j_rmse={_fmt(res['mean_joint_rmse_rad'], '.3f')} "
            f"up_rmse={_fmt(res['mean_upper_body_rmse_rad'], '.3f')} "
            f"jerk={_fmt(res['mean_rms_jerk_rad_s3'], '.1f')} "
            f">6Hz={_fmt(res['mean_acc_power_above_6hz_ratio'], '.3f')} "
            f"da={_fmt(res['mean_action_da_rms'], '.4f')} "
            f"slip={_fmt(res['mean_foot_slip_per_step_m'], '.1f', scale=1000.0)}mm"
        )
    else:
        json_path, csv_path, count = collect_rl_runs_ledger(args.runs_root, args.out_dir)
        print(f"Wrote {count} runs to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
