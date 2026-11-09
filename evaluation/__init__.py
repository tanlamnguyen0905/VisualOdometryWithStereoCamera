"""Evaluation package for Stereo Visual Odometry (ATE, RPE, Diagnostics).

Implements FR-23..FR-26 & Gate G2 (docs/PROJECT_DEFINITION.md §5.1 & §6.3).
"""

from __future__ import annotations

from evaluation.ate import compute_ate, umeyama_alignment
from evaluation.diagnostics import (
    compute_hessian_diagnostics,
    compute_scale_drift,
    summarize_diagnostics,
)
from evaluation.rpe import compute_rpe, rotation_error_deg, trajectory_distances

__all__ = [
    "compute_ate",
    "compute_hessian_diagnostics",
    "compute_rpe",
    "compute_scale_drift",
    "rotation_error_deg",
    "summarize_diagnostics",
    "trajectory_distances",
    "umeyama_alignment",
]

