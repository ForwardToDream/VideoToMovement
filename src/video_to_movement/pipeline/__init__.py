"""End-to-end pipeline orchestration layer."""

from .runner import DEFAULT_PIPELINE_CONFIG, run_pipeline

__all__ = ["DEFAULT_PIPELINE_CONFIG", "run_pipeline"]
