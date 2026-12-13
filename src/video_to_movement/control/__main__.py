"""CLI for formal SuperMimic RL policy training, ONNX export, and GPU evaluation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from video_to_movement.common import load_robot_config

from .config import load_control_config
from .supermimic_trainer import (
    MODEL_PRESETS,
    SuperMimicTrainConfig,
    evaluate_supermimic_policy_gpu,
    load_archived_rl_configs,
    load_motion_dataset_from_archive,
    load_motion_dataset_from_batch,
    train_supermimic_policy,
)

DEFAULT_ROBOT_CONFIG = Path("config/robots/roban_s17/robot_roban_s17.yaml")
DEFAULT_CONTROL_CONFIG = Path("config/robots/roban_s17/control_roban_s17.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or evaluate the formal SuperMimic GenCoord RL tracking controller."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a universal ONNX RL tracker on GPU.")
    p_train.add_argument("batch", type=Path, help="Pipeline batch-*.json containing optimized clips.")
    p_train.add_argument("--out", type=Path, required=True, help="Output run directory.")
    p_train.add_argument("--robot-config", type=Path, default=DEFAULT_ROBOT_CONFIG)
    p_train.add_argument("--control-config", type=Path, default=DEFAULT_CONTROL_CONFIG)
    p_train.add_argument("--iterations", type=int, default=None)
    p_train.add_argument("--num-envs", type=int, default=None)
    p_train.add_argument("--horizon", type=int, default=None)
    p_train.add_argument("--actor-obs", choices=("proprio", "rep_state"), default=None)
    p_train.add_argument("--history-length", type=int, default=None)
    p_train.add_argument("--model-size", choices=tuple(MODEL_PRESETS), default=None)
    p_train.add_argument("--action-rate-weight", type=float, default=None)
    p_train.add_argument(
        "--exclude-clips",
        nargs="*",
        default=(),
        help="Optional clip names to exclude from training split.",
    )
    p_train.add_argument("--log-interval", type=int, default=250)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--holdout-every", type=int, default=4)
    p_train.add_argument(
        "--install",
        action="store_true",
        help="Install exported policy.onnx + policy_meta.json to control.rl_tracker.policy_checkpoint.",
    )

    p_eval = sub.add_parser("eval-gpu", help="Evaluate a trained run on held-out clips in mjlab GPU.")
    p_eval.add_argument("run", type=Path, help="Completed training run directory.")
    p_eval.add_argument("--robot-config", type=Path, default=DEFAULT_ROBOT_CONFIG)
    p_eval.add_argument("--control-config", type=Path, default=DEFAULT_CONTROL_CONFIG)
    p_eval.add_argument("--holdout-every", type=int, default=4)

    args = parser.parse_args()
    if args.command == "train":
        robot_cfg = load_robot_config(args.robot_config)
        ctrl_cfg = load_control_config(args.control_config, args.robot_config)
        if args.action_rate_weight is not None:
            rewards = {k: dict(v) for k, v in ctrl_cfg.rl_tracker.reward_terms.items()}
            rewards["action_rate_l2"] = {"weight": float(args.action_rate_weight)}
            ctrl_cfg.rl_tracker = replace(ctrl_cfg.rl_tracker, reward_terms=rewards)
        entries, fingerprint = load_motion_dataset_from_batch(
            args.batch, ctrl_cfg, robot_cfg, holdout_every=args.holdout_every
        )
        excluded = set(args.exclude_clips)
        if excluded:
            entries = [
                replace(e, split="excluded") if (e.split == "train" and e.name in excluded) else e
                for e in entries
            ]
        tcfg = SuperMimicTrainConfig(
            iterations=args.iterations,
            num_envs=args.num_envs,
            horizon=args.horizon,
            actor_obs=args.actor_obs,
            history_length=args.history_length,
            model_size=args.model_size,
            log_interval=args.log_interval,
            seed=args.seed,
        )
        install_target = ctrl_cfg.rl_policy_checkpoint if args.install else None
        result = train_supermimic_policy(
            entries,
            ctrl_cfg,
            robot_cfg,
            args.out,
            tcfg,
            batch_path=args.batch,
            fingerprint=fingerprint,
            install_target=install_target,
            robot_cfg_path=args.robot_config,
            control_cfg_path=args.control_config,
        )
    else:
        _, _, robot_cfg, ctrl_cfg = load_archived_rl_configs(
            args.run, args.robot_config, args.control_config
        )
        entries = load_motion_dataset_from_archive(args.run, ctrl_cfg, robot_cfg)
        if entries is None:
            meta = json.loads((args.run / "input.json").read_text(encoding="utf-8"))
            batch_raw = meta.get("batch")
            if not batch_raw:
                raise ValueError(f"Training manifest {args.run / 'input.json'} is missing 'batch'")
            entries, fingerprint = load_motion_dataset_from_batch(
                Path(batch_raw), ctrl_cfg, robot_cfg, holdout_every=args.holdout_every
            )
            saved_split = meta.get("split")
            if isinstance(saved_split, dict):
                entries = [replace(e, split=str(saved_split.get(e.name, e.split))) for e in entries]
            if meta.get("fingerprint") and meta["fingerprint"] != fingerprint:
                raise ValueError("Reference batch or MJCF changed since training")
        result = evaluate_supermimic_policy_gpu(args.run, entries, ctrl_cfg, robot_cfg)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
