"""Test the upstream GenCoord actor on held-out clips using the mjlab simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td

from .s17 import configure, export_clips
from .tracking import Tracking


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    meta = json.loads((run / "input.json").read_text())
    if not (run / "completed.json").is_file():
        parser.error("Training incomplete")
    env = Tracking(Path(meta["batch"]))
    if meta["fingerprint"] != env.fingerprint or meta["split"] != {
        x.name: x.split for x in env.clips
    }:
        parser.error("Reference batch or split changed")
    files = export_clips(env, run / "test", split="test")
    if not files:
        parser.error("No test clips")
    cfg = configure(
        env,
        files,
        action_scale=meta.get("action_scale"),
        solver_iters=meta.get("solver_iters", 20),
    )
    cfg.seed = meta["seed"]
    device = setup_device("cuda:0")
    sim = create_env(cfg, len(files) * 5, device)
    runner = load_runner_cfg(meta)
    wm = build_world_model(runner, sim, device)
    actor = build_actor(runner, wm, device)
    actor.set_slot_mix({"motion": 1.0})
    (checkpoint,) = run.glob("logs/*/*/actor.pt")
    actor.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    actor.eval()
    sim.reset()
    cmd = sim.unwrapped.command_manager.get_term("motion")
    rows = []
    first = 0
    steps = round(3 * env.hz)
    for name, end in zip(
        cmd.motion.motion_names, cmd.motion.motion_ends.tolist(), strict=True
    ):
        if end - first <= steps:
            raise ValueError(f"{name} shorter than test window")
        for frame in np.linspace(first, end - 1 - steps, 5, dtype=int):
            cmd.reset_to_frame(torch.tensor([len(rows)], device=device), int(frame))
            rows.append({"clip": name, "start": int(frame - first)})
        first = end
    sim.unwrapped.sim.forward()
    cmd.update_relative_body_poses()
    obs = sim.get_observations()
    rep = wm.representation
    history_length = int(runner.history_length)
    sensor = rep.compute_actor_sensor(rep.represent(obs["full_state"]), obs["actor"])
    history = sensor[:, None].repeat(1, history_length, 1)

    alive = torch.ones(sim.num_envs, device=device, dtype=torch.bool)
    survived = torch.zeros_like(alive, dtype=torch.long)
    joint_sq_sum = torch.zeros(sim.num_envs, device=device)
    anchor_pos_sum = torch.zeros(sim.num_envs, device=device)
    robot = sim.unwrapped.scene["robot"]

    with torch.inference_mode():
        for _ in range(steps):
            inputs = build_actor_obs_td(
                {"motion": extract_actor_goal(obs["goal"])}, history
            )
            action = actor(inputs)
            if not torch.isfinite(action).all():
                raise FloatingPointError("Invalid policy action")
            obs, _, _, _ = sim.step(action)
            alive &= ~sim.unwrapped.reset_terminated
            survived += alive
            q_err = (robot.data.joint_pos - cmd.joint_pos).pow(2).mean(dim=-1)
            pos_err = (cmd.robot_anchor_pos_w - cmd.anchor_pos_w).norm(dim=-1)
            joint_sq_sum += torch.where(alive, q_err, torch.zeros_like(q_err))
            anchor_pos_sum += torch.where(alive, pos_err, torch.zeros_like(pos_err))
            next_sensor = rep.compute_actor_sensor(
                rep.represent(obs["full_state"]), obs["actor"]
            )
            if history_length > 1:
                history = torch.cat([history[:, 1:], next_sensor[:, None]], dim=1)
            else:
                history = next_sensor[:, None]
    sim.close()

    joint_rmse = torch.sqrt(joint_sq_sum / survived.clamp(min=1))
    anchor_pos_mean = anchor_pos_sum / survived.clamp(min=1)
    for row, count, jrmse, aperr in zip(
        rows,
        survived.tolist(),
        joint_rmse.tolist(),
        anchor_pos_mean.tolist(),
        strict=True,
    ):
        row.update(
            survived_s=count / env.hz,
            completed=count == steps,
            joint_rmse_rad=float(jrmse) if count > 0 else None,
            anchor_pos_err_m=float(aperr) if count > 0 else None,
        )
    result = {
        "actor_obs": runner.actor_obs,
        "history_length": history_length,
        "mean_s": float(survived.float().mean().item() / env.hz),
        "success": int(alive.sum().item()),
        "total_windows": len(rows),
        "mean_joint_rmse_rad": float(joint_rmse.mean().item()),
        "mean_anchor_pos_err_m": float(anchor_pos_mean.mean().item()),
        "windows": rows,
    }
    (run / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
