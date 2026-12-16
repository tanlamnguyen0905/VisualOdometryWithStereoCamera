"""Unit tests for ATE, RPE, and trajectory/Hessian diagnostics modules."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.ate import compute_ate, umeyama_alignment
from evaluation.diagnostics import (
    compute_hessian_diagnostics,
    compute_scale_drift,
    summarize_diagnostics,
)
from evaluation.rpe import compute_rpe


def _make_synthetic_trajectory(num_poses: int = 50, step_z: float = 2.5) -> np.ndarray:
    """Create a synthetic forward-moving SE(3) trajectory of length (num_poses - 1) * step_z meters."""
    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], num_poses, axis=0)
    for i in range(num_poses):
        poses[i, 0, 3] = 0.5 * np.sin(0.1 * i)
        poses[i, 1, 3] = 0.2 * np.cos(0.1 * i)
        poses[i, 2, 3] = i * step_z
    return poses


def test_ate_zero_on_rigidly_transformed_trajectory() -> None:
    """Verify SE(3) Umeyama alignment yields 0 ATE when prediction is rotated/translated."""
    gt = _make_synthetic_trajectory(num_poses=40, step_z=2.0)

    # Apply a known rigid SE(3) transformation to the trajectory
    angle = np.radians(25.0)
    R_true = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_true = np.array([10.0, -5.0, 3.0], dtype=np.float64)

    pred = gt.copy()
    pred[:, :3, 3] = (gt[:, :3, 3] @ R_true) + t_true

    res_se3 = compute_ate(gt, pred, align="se3")
    assert res_se3["rmse"] < 1e-6
    assert res_se3["aligned_with_scale"] is False
    assert np.isclose(res_se3["scale"], 1.0)


def test_ate_sim3_recovers_scale() -> None:
    """Verify Sim(3) alignment recovers scale factor and yields 0 ATE."""
    gt = _make_synthetic_trajectory(num_poses=40, step_z=2.0)
    pred = gt.copy()
    pred[:, :3, 3] *= 0.8  # 20% scale compression

    res_se3 = compute_ate(gt, pred, align="se3")
    assert res_se3["rmse"] > 1.0  # Unscaled SE(3) has large error

    res_sim3 = compute_ate(gt, pred, align="sim3")
    assert res_sim3["rmse"] < 1e-6
    assert res_sim3["aligned_with_scale"] is True
    assert np.isclose(res_sim3["scale"], 1.25, atol=1e-4)


def test_rpe_zero_on_identical_and_positive_under_drift() -> None:
    """Verify RPE is 0 on identical poses and accurately measures KITTI 100m segment drift."""
    # 60 poses * 2.5m = 147.5m (> 100m so KITTI 100m segment evaluation triggers)
    gt = _make_synthetic_trajectory(num_poses=60, step_z=2.5)
    res_zero = compute_rpe(gt, gt, delta_frames=1)
    assert res_zero["trans_rmse"] < 1e-9
    assert res_zero["rot_mean"] < 1e-9
    assert res_zero["t_err"] < 1e-9
    assert res_zero["r_err"] < 1e-9
    assert res_zero["num_kitti_segments"] > 0

    # Inject 5% translational drift along z
    pred = gt.copy()
    pred[:, 2, 3] *= 1.05
    res_drift = compute_rpe(gt, pred, delta_frames=1)
    assert res_drift["t_err"] > 4.0 and res_drift["t_err"] < 6.0
    assert np.isclose(res_drift["trans_mean"], 2.5 * 0.05, atol=1e-2)


def test_diagnostics_hessian_and_scale_drift() -> None:
    """Verify Hessian condition number, rank, and scale drift diagnostics."""
    gt = _make_synthetic_trajectory(num_poses=20, step_z=2.0)
    pred = gt.copy()
    pred[:, :3, 3] *= 1.10  # 10% scale expansion

    drift = compute_scale_drift(gt, pred)
    assert np.isclose(drift, 0.10, atol=1e-3)

    # Full-rank well-conditioned Jacobian (12 x 6)
    J = np.vstack([np.eye(6), 2.0 * np.eye(6)])
    weights = np.ones(12)
    h_diag = compute_hessian_diagnostics(J, weights=weights)
    assert h_diag["hessian_rank"] == 6
    assert np.isclose(h_diag["hessian_cond"], 1.0, atol=1e-6)

    records = [
        {"n_inliers": 120, "inlier_gain": 25, "hessian_cond": 45.0, "mask_ratio": 0.20, "moving_ratio": 0.08, "semantic_skipped": False},
        {"n_inliers": 110, "inlier_gain": 20, "hessian_cond": 55.0, "mask_ratio": 0.22, "moving_ratio": 0.10, "semantic_skipped": True},
    ]
    summary = summarize_diagnostics(gt, pred, per_frame_records=records)
    assert np.isclose(summary["inlier_gain"], 22.5)
    assert np.isclose(summary["hessian_cond"], 50.0)
    assert np.isclose(summary["skip_ratio"], 0.5)
    assert np.isclose(summary["failure_rate"], 0.0)


def test_result_stereo_ba_csv_and_summary_plots(tmp_path) -> None:
    """Verify consolidated result_stereo_ba.csv has 66 clean rows and plot_summary_from_csv renders PNGs."""
    import csv
    from pathlib import Path
    from scripts.plot_pareto import plot_summary_from_csv

    csv_path = Path("result_stereo_ba.csv")
    assert csv_path.is_file(), "Missing consolidated result_stereo_ba.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 66
    methods = {r["method"] for r in rows}
    assert methods == {
        "M1_stereo_ba",
        "M2_mask_stereo_ba",
        "M2_hard_stereo_ba",
        "M2b_soft_stereo_ba",
        "M3_R5_stereo_ba",
        "M3_R6_stereo_consistent",
    }
    for r in rows:
        assert np.isfinite(float(r["ate_rmse_m"]))
        assert np.isfinite(float(r["rpe_t_err_pct"]))
        assert np.isfinite(float(r["rpe_r_err_deg_100m"]))

    out_figs = plot_summary_from_csv(csv_path, tmp_path, baseline_csv=Path("result_new.csv"))
    assert len(out_figs) == 3
    for fig_p in out_figs:
        assert fig_p.is_file() and fig_p.stat().st_size > 10_000


