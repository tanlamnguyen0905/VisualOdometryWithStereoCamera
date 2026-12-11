"""Trajectory evaluation and visualization package (`ATE`, `RPE`, diagnostics, BEV/3-D plots).

See `docs/PROJECT_DEFINITION.md §4` for metric conventions and evaluation protocols.
"""

from __future__ import annotations

from evaluation.ate import compute_ate, umeyama_alignment
from evaluation.diagnostics import (
    compute_hessian_diagnostics,
    compute_scale_drift,
    summarize_diagnostics,
)
from evaluation.rpe import compute_rpe, rotation_error_deg, trajectory_distances
from evaluation.trajectory_visualization import (
    align_poses_for_plot,
    build_plotly_trajectory_2d,
    build_plotly_trajectory_3d,
    plot_trajectory_bev_matplotlib,
    render_feature_overlay,
)

__all__ = [
    "align_poses_for_plot",
    "build_plotly_trajectory_2d",
    "build_plotly_trajectory_3d",
    "compute_ate",
    "compute_hessian_diagnostics",
    "compute_rpe",
    "compute_scale_drift",
    "plot_trajectory_bev_matplotlib",
    "render_feature_overlay",
    "rotation_error_deg",
    "summarize_diagnostics",
    "trajectory_distances",
    "umeyama_alignment",
]

