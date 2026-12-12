"""Replay all methods on matching starts. Metrics exclude the failed frame and later data."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from video_to_movement.common import (
    RobotTrajectoryData,
    load_human_motion,
    save_robot_trajectory,
)
from video_to_movement.evaluation import (
    compute_motion_fidelity,
    compute_trajectory_metrics,
)

from .tracking import ROBOT, Clip, N, Tracking, features


def foot_load(env):
    """Normal force and force-weighted tangential speed at actual ground contacts."""
    m, d = env.model, env.data
    floor = m.geom("floor").id
    landmarks = env.robot.pose_landmarks
    sides = {
        m.body(name).id: i
        for pair in (landmarks.ankles, landmarks.toes)
        for i, name in enumerate(pair)
    }
    load = np.zeros(2)
    slip = 0.0
    wrench, vel = np.empty(6), np.empty(6)
    for i, contact in enumerate(d.contact):
        if floor not in contact.geom:
            continue
        body = m.geom_bodyid[
            contact.geom[0] if contact.geom[1] == floor else contact.geom[1]
        ]
        if body not in sides:
            continue
        mj.mj_contactForce(m, d, i, wrench)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, body, vel, 0)
        speed = vel[3:] + np.cross(vel[:3], contact.pos - d.xipos[body])
        load[sides[body]] += wrench[0]
        slip += wrench[0] * np.linalg.norm(speed[:2])
    return load, slip


def trajectory(env, q):
    return RobotTrajectoryData(
        env.cfg.robot,
        env.hz,
        q[:, :3],
        q[:, 3:7],
        q[:, 7:],
        env.robot.xml_order,
        "wxyz",
    )


@torch.inference_mode()
def rollout(env, actor, clip, start, limit, out=None):
    obs, _ = env.reset(options={"clip": clip, "start": start})
    poses = [env.data.qpos.copy()]
    rewards, loads, torques, saturation = [], [], [], []
    slip = 0.0
    for step in range(1, limit + 1):
        action = (
            np.zeros(N, np.float32)
            if actor is None
            else actor(torch.from_numpy(obs)).numpy()
        )
        obs, r, failed, end, info = env.step(action)
        if failed:
            break
        poses.append(env.data.qpos.copy())
        rewards.append(r)
        saturation.append(info["saturation"])
        if out is not None:
            load, speed = foot_load(env)
            loads.append(load)
            slip += speed
            torques.append(env.data.qfrc_actuator[6:].copy())
        if end:
            break
    q = np.stack(poses)
    ref = clip.q[start : start + len(q)]
    prefix = round(0.2 * env.hz)
    error = q[1:, 7:] - ref[1:, 7:]
    result = {
        "clip": clip.name,
        "split": clip.split,
        "start": start,
        "survived_s": len(rewards) / env.hz,
        "success": not failed,
        "failure_s": step / env.hz if failed else None,
        "reward_per_requested_step": float(sum(rewards) / limit),
        "first_200ms_rmse_rad": float(np.sqrt(np.mean(error[:prefix] ** 2)))
        if len(error) >= prefix
        else None,
        "joint_rmse_rad": float(np.sqrt(np.mean(error**2))) if rewards else None,
    }
    if out is not None:
        actual = trajectory(env, q)
        save_robot_trajectory(actual, out / "executed.npz")
        np.savez_compressed(
            out / "physics.npz",
            time_s=np.arange(1, len(q)) / env.hz,
            foot_normal_n=np.reshape(loads, (-1, 2)),
            joint_torque_nm=np.reshape(torques, (-1, N)),
        )
        result.update(
            slip_m_s=float(slip / np.sum(loads)) if np.sum(loads) > 0 else None,
            saturation=float(np.mean(saturation)) if rewards else None,
            jerk_rad_s3=compute_trajectory_metrics(actual)["rms_jerk_rad_s3"]
            if len(q) > 4
            else None,
        )
        human = load_human_motion(clip.directory / "vision/motion.npz")
        fidelity = compute_motion_fidelity(human, trajectory(env, ref), actual, ROBOT)
        if fidelity["status"] == "measured":
            result["human_to_reference"] = fidelity["retargeted"]
            result["human_to_execution"] = fidelity["optimized"]
    return result


def standing(env):
    """Configured default pose and MJCF base height, zero velocity, no policy."""
    q = np.tile(env.model.qpos0, (int(3 * env.hz) + 1, 1))
    q[:, 7:] = [env.robot.default_standing_dof_pos[k] for k in env.robot.xml_order]
    v = np.zeros((len(q), env.model.nv))
    clip = Clip("standing", "synthetic", "audit", Path(), q, v, features(q, v))
    raw = rollout(env, None, clip, 0, len(q) - 1)
    env.reset(options={"clip": clip, "start": 0})
    floor = env.model.geom("floor").id
    lift = max([0.0] + [-c.dist for c in env.data.contact if floor in c.geom])
    q[:, 2] += lift
    clip.targets = features(q, v)
    return {
        "default": raw,
        "initial_overlap_m": float(lift),
        "corrected": rollout(env, None, clip, 0, len(q) - 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    env = Tracking(args.batch)
    summary = {"fingerprint": env.fingerprint, "standing_pd": standing(env), "runs": []}
    budget = None
    for run in args.directory.iterdir():
        if run.is_dir() and run.name != "pd" and not (run / "train.json").is_file():
            parser.error(f"Incomplete training directory: {run}")
    for file in [None, *sorted(args.directory.glob("*/train.json"))]:
        if file is None:
            meta = {"method": "pd", "seed": None}
            actor = None
            path = args.directory / "pd"
        else:
            meta = json.loads(file.read_text())
            budget = budget or meta["steps"]
            if (
                meta["fingerprint"] != env.fingerprint
                or meta["steps"] != budget
                or meta["split"] != {x.name: x.split for x in env.clips}
            ):
                raise ValueError(f"Inputs, split or budget changed: {file}")
            path = file.parent
            actor = torch.jit.load(str(path / "policy.pt")).eval()
        full, windows = [], []
        for clip in env.clips:
            full.append(rollout(env, actor, clip, 0, len(clip.q) - 1, path / clip.name))
            if clip.split == "test":
                steps = min(round(3 * env.hz), len(clip.q) - 1)
                for start in np.unique(
                    np.linspace(0, len(clip.q) - 1 - steps, 5, dtype=int)
                ):
                    windows.append(rollout(env, actor, clip, int(start), steps))
        (path / "evaluation.json").write_text(
            json.dumps({"full": full, "windows": windows}, indent=2, allow_nan=False)
        )
        stats = {
            **meta,
            "full_success": sum(x["success"] for x in full),
            "test_windows": len(windows),
            "test_success": sum(x["success"] for x in windows),
        }
        if windows:
            stats["prefix_count"] = sum(
                x["first_200ms_rmse_rad"] is not None for x in windows
            )
            for key in (
                "survived_s",
                "reward_per_requested_step",
                "joint_rmse_rad",
                "first_200ms_rmse_rad",
            ):
                values = [x[key] for x in windows if x[key] is not None]
                stats[key] = float(np.mean(values)) if values else None
        summary["runs"].append(stats)
        print(path.name, stats.get("survived_s"), stats["test_success"], flush=True)
    (args.directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
