"""Simulation stage: MuJoCo kinematic playback and physics rollout."""

from .rollout import (
    SimulationResult,
    launch_interactive_viewer,
    run_kinematic_playback,
    run_physics_rollout,
)
from .video import (
    render_four_panel_comparison,
    render_side_by_side_comparison,
    render_three_panel_comparison,
)

__all__ = [
    "SimulationResult",
    "launch_interactive_viewer",
    "render_four_panel_comparison",
    "render_side_by_side_comparison",
    "render_three_panel_comparison",
    "run_kinematic_playback",
    "run_physics_rollout",
]
