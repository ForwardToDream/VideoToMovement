"""One CPU run, with a common deterministic TorchScript policy for evaluation."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.noise import NormalActionNoise

from .tracking import N, Tracking
from .world import train_world


def train(method, env, steps, seed, out):
    if method == "world":
        return train_world(env, steps, seed, out)
    kwargs = {"env": env, "seed": seed, "device": "cpu", "batch_size": 64}
    if method == "ppo":
        model = PPO(
            "MlpPolicy",
            n_steps=512,
            n_epochs=5,
            policy_kwargs={"net_arch": [96, 96], "log_std_init": -1.5},
            **kwargs,
        )
    else:
        model = TD3(
            "MlpPolicy",
            learning_rate=0.0003,
            buffer_size=min(steps, 32768),
            learning_starts=512,
            train_freq=4,
            gradient_steps=1,
            action_noise=NormalActionNoise(np.zeros(N), 0.22 * np.ones(N)),
            policy_kwargs={"net_arch": [96, 96]},
            **kwargs,
        )
    model.learn(total_timesteps=steps)
    if model.num_timesteps != steps:
        raise RuntimeError("Sample budget mismatch")
    model.save(out / "model")
    if method == "ppo":
        p = model.policy
        return torch.nn.Sequential(
            p.mlp_extractor.policy_net, p.action_net, torch.nn.Hardtanh()
        )
    return model.actor.mu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("method", choices=["ppo", "td3", "world"])
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 2560 or args.steps % 512:
        parser.error("steps must be a multiple of 512 and at least 2560")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    env = Tracking(args.batch)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    cpu = time.process_time()
    actor = train(args.method, env, args.steps, args.seed, args.out)
    cpu = time.process_time() - cpu
    elapsed = time.perf_counter() - start
    torch.jit.script(actor.eval()).save(str(args.out / "policy.pt"))
    summary = dict(
        vars(args),
        seconds=elapsed,
        cpu_seconds=cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        fingerprint=env.fingerprint,
        torch=torch.__version__,
        split={x.name: x.split for x in env.clips},
    )
    (args.out / "train.json").write_text(json.dumps(summary, default=str, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
