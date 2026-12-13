"""End-to-end pipeline orchestration layer."""

from __future__ import annotations

from .runner import DEFAULT_PIPELINE_CONFIG, run_pipeline, run_pipeline_batch

__all__ = [
    "DEFAULT_PIPELINE_CONFIG",
    "collect_rl_runs_ledger",
    "evaluate_rl_run_cpu",
    "run_pipeline",
    "run_pipeline_batch",
]


def __getattr__(name: str):
    if name in {"collect_rl_runs_ledger", "evaluate_rl_run_cpu"}:
        from . import rl_eval

        return getattr(rl_eval, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
