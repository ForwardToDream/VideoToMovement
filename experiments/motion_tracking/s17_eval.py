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
    cfg = configure(env, files)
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
    alive = torch.ones(sim.num_envs, device=device, dtype=torch.bool)
    survived = torch.zeros_like(alive, dtype=torch.long)
    with torch.inference_mode():
        for _ in range(steps):
            rep = wm.representation
            sensor = rep.compute_actor_sensor(
                rep.represent(obs["full_state"]), obs["actor"]
            )
            inputs = build_actor_obs_td(
                {"motion": extract_actor_goal(obs["goal"])}, sensor[:, None]
            )
            action = actor(inputs)
            if not torch.isfinite(action).all():
                raise FloatingPointError("Invalid policy action")
            obs, _, _, _ = sim.step(action)
            # Once a window fails, ignore its automatically reset episode.
            alive &= ~sim.unwrapped.reset_terminated
            survived += alive
    sim.close()
    for row, count in zip(rows, survived.tolist(), strict=True):
        row.update(survived_s=count / env.hz, completed=count == steps)
    result = {
        "mean_s": float(survived.float().mean().item() / env.hz),
        "success": int(alive.sum().item()),
        "windows": rows,
    }
    (run / "test.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
