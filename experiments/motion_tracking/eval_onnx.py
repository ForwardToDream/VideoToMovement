"""Evaluate an exported universal SuperMimic ONNX policy in native CPU MuJoCo."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from video_to_movement.common import (
    RobotTrajectoryData,
    load_human_motion,
    load_robot_trajectory,
    save_robot_trajectory,
)
from video_to_movement.control import RLMotionTrackingController, load_control_config
from video_to_movement.evaluation import (
    compute_motion_fidelity,
    compute_tracking_and_stability_metrics,
)
from video_to_movement.simulation import run_physics_rollout

CONFIG = Path("config/robots/roban_s17")
ROBOT = CONFIG / "robot_roban_s17.yaml"
CONTROL = CONFIG / "control_roban_s17.yaml"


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


def _rollout_window(ctrl, ctrl_cfg, traj, *, out_dir=None, render_video=False):
    ctrl.reset(traj)
    res = run_physics_rollout(
        traj,
        ctrl_cfg.mjcf_xml,
        state_ctrl_fn=ctrl.compute_torques_from_state,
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
    )
    survived_s = (
        (res.survived_steps - 1) / traj.fps
        if res.fell_at_step is not None
        else (res.total_steps - 1) / traj.fps
    )
    n_ok = max(res.survived_steps, 1)
    q_err = res.sim_dof_pos[:n_ok] - traj.dof_pos[:n_ok]
    root_err = np.linalg.norm(res.sim_root_pos[:n_ok] - traj.root_pos[:n_ok], axis=-1)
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
    return res, {
        "survived_s": float(max(survived_s, 0.0)),
        "completed": res.fell_at_step is None,
        "joint_rmse_rad": float(np.sqrt(np.mean(q_err**2))),
        "root_pos_err_m": float(np.mean(root_err)),
        "torque_saturation_rate": float(res.torque_saturation_rate),
        "episode_survival_ratio": float(metrics["episode_survival_ratio"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="SuperMimic run directory with policy.onnx")
    parser.add_argument("--full-clips", action="store_true", help="Also evaluate full test clips")
    args = parser.parse_args()

    run = args.run.resolve()
    meta = json.loads((run / "input.json").read_text())
    batch = json.loads(Path(meta["batch"]).read_text())
    ctrl_cfg = load_control_config(CONTROL, ROBOT)
    ctrl = RLMotionTrackingController.from_checkpoint(run / "policy.onnx", ctrl_cfg)

    test_runs = [r for r in batch["runs"] if meta["split"].get(r["clip"]) == "test"]
    windows = []
    full = []
    for row in test_runs:
        clip_dir = Path(row["run_dir"])
        traj = load_robot_trajectory(clip_dir / "trajectory_opt/optimized.pkl")
        t_len = len(traj.root_pos)
        win_steps = min(round(3 * traj.fps), t_len - 1)
        for start in np.unique(np.linspace(0, t_len - 1 - win_steps, 5, dtype=int)):
            sub = _slice_traj(traj, int(start), win_steps + 1)
            _, stats = _rollout_window(ctrl, ctrl_cfg, sub)
            windows.append({"clip": row["clip"], "start": int(start), **stats})
        if args.full_clips:
            out_clip = run / "cpu_mujoco" / row["clip"]
            res, stats = _rollout_window(ctrl, ctrl_cfg, traj, out_dir=out_clip)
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
            human = load_human_motion(clip_dir / "vision/motion.npz")
            fid = compute_motion_fidelity(human, traj, executed, ROBOT)
            if fid.get("status") == "measured":
                stats["human_to_rl_execution"] = fid["optimized"]
            full.append({"clip": row["clip"], "duration_s": (t_len - 1) / traj.fps, **stats})

    result = {
        "policy": str(run / "policy.onnx"),
        "actor_obs": ctrl.meta.actor_obs,
        "history_length": ctrl.meta.history_length,
        "mean_s": float(np.mean([w["survived_s"] for w in windows])),
        "success": sum(1 for w in windows if w["completed"]),
        "total_windows": len(windows),
        "mean_joint_rmse_rad": float(np.mean([w["joint_rmse_rad"] for w in windows])),
        "mean_root_pos_err_m": float(np.mean([w["root_pos_err_m"] for w in windows])),
        "windows": windows,
        "full": full,
    }
    out_path = run / "cpu_mujoco_test.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
