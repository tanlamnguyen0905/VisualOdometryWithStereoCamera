"""Auxiliary VO diagnostics: Hessian conditioning, scale drift, inlier gain, and mask statistics.

Implements FR-26 & G2 (docs/PROJECT_DEFINITION.md §5.1 & §6.3).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from stereo_vo.dataset import load_kitti_poses


def compute_hessian_diagnostics(
    jacobian: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compute condition number and numerical rank of the pose normal matrix `H = J^T W J` (FR-26).

    Args:
        jacobian: Residual Jacobian `J` of shape `(M, D)` (commonly `D = 6` for `SE(3)` pose).
        weights: Optional 1-D weight array `w` of length `M` (diagonal of `W`).

    Returns:
        Dictionary with `hessian_cond` (float) and `hessian_rank` (int).
    """
    J = np.asarray(jacobian, dtype=np.float64)
    if J.ndim != 2 or J.shape[0] == 0 or J.shape[1] == 0:
        return {"hessian_cond": float("inf"), "hessian_rank": 0}

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
        Jw = J * np.sqrt(np.clip(w, 0.0, None))
    else:
        Jw = J

    H = Jw.T @ Jw
    svals = np.linalg.svd(H, compute_uv=False)
    rank = int(np.sum(svals > 1e-9))
    if svals[-1] <= 1e-12 or svals[0] <= 1e-12:
        cond = float(svals[0] / max(float(svals[-1]), 1e-12))
    else:
        cond = float(svals[0] / svals[-1])
    return {"hessian_cond": cond, "hessian_rank": rank}


def compute_scale_drift(gt_poses: np.ndarray, pred_poses: np.ndarray) -> float:
    """Compute relative translational scale drift `| ||t_pred|| - ||t_gt|| | / ||t_gt||` (FR-26).

    Args:
        gt_poses: `(N, 4, 4)` ground-truth `SE(3)` poses.
        pred_poses: `(N, 4, 4)` predicted `SE(3)` poses.

    Returns:
        Mean relative scale drift ratio (dimensionless float, `0.0` for perfect scale).
    """
    gt = np.asarray(gt_poses, dtype=np.float64)
    pred = np.asarray(pred_poses, dtype=np.float64)
    if gt.shape != pred.shape or len(gt) < 2:
        return 0.0

    gt_steps = np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1)
    pred_steps = np.linalg.norm(np.diff(pred[:, :3, 3], axis=0), axis=1)

    total_gt = float(np.sum(gt_steps))
    total_pred = float(np.sum(pred_steps))
    if total_gt <= 1e-9:
        return 0.0
    return float(abs(total_pred - total_gt) / total_gt)


def summarize_diagnostics(
    gt_poses: np.ndarray,
    pred_poses: np.ndarray,
    per_frame_records: Optional[Sequence[Mapping[str, Any]]] = None,
    inlier_threshold: int = 20,
) -> dict[str, Any]:
    """Aggregate trajectory and per-frame VO diagnostics (FR-26).

    Args:
        gt_poses: `(N, 4, 4)` ground-truth `SE(3)` poses.
        pred_poses: `(N, 4, 4)` predicted `SE(3)` poses.
        per_frame_records: Optional sequence of per-frame dicts (or loaded `per_frame.csv` rows).
        inlier_threshold: Minimum inlier count below which a frame is counted toward `failure_rate`.

    Returns:
        Dictionary of summary diagnostics ready for `metrics.json["diagnostics"]`.
    """
    scale_drift = compute_scale_drift(gt_poses, pred_poses)
    if not per_frame_records:
        return {
            "scale_drift": scale_drift,
            "inlier_gain": 0.0,
            "hessian_cond": 1.0,
            "mask_ratio": 0.0,
            "moving_ratio": 0.0,
            "parked_kept": 0.0,
            "skip_ratio": 0.0,
            "failure_rate": 0.0,
            "mean_inliers": 0.0,
        }

    def _col(key: str, default: float = 0.0) -> np.ndarray:
        vals = []
        for r in per_frame_records:
            v = r.get(key, default)
            if isinstance(v, str):
                if v.lower() in ("true", "false"):
                    vals.append(1.0 if v.lower() == "true" else 0.0)
                else:
                    vals.append(float(v) if v != "" else default)
            elif isinstance(v, bool):
                vals.append(1.0 if v else 0.0)
            else:
                vals.append(float(v))
        return np.asarray(vals, dtype=np.float64)

    n_inliers = _col("n_inliers", 100.0)
    inlier_gain = _col("inlier_gain", 0.0)
    hessian_cond = _col("hessian_cond", 1.0)
    mask_ratio = _col("mask_ratio", 0.0)
    moving_ratio = _col("moving_ratio", 0.0)
    parked_kept = _col("parked_kept", np.maximum(0.0, mask_ratio - moving_ratio))
    skipped = _col("semantic_skipped", 0.0)

    finite_cond = hessian_cond[np.isfinite(hessian_cond)]
    mean_cond = float(np.mean(finite_cond)) if len(finite_cond) > 0 else float("inf")
    failures = np.mean((n_inliers < inlier_threshold).astype(np.float64))

    return {
        "scale_drift": scale_drift,
        "inlier_gain": float(np.mean(inlier_gain)),
        "hessian_cond": mean_cond,
        "mask_ratio": float(np.mean(mask_ratio)),
        "moving_ratio": float(np.mean(moving_ratio)),
        "parked_kept": float(np.mean(parked_kept)),
        "skip_ratio": float(np.mean(skipped)),
        "failure_rate": float(failures),
        "mean_inliers": float(np.mean(n_inliers)),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python -m evaluation.diagnostics`."""
    parser = argparse.ArgumentParser(description="Compute VO auxiliary diagnostics (FR-26).")
    parser.add_argument("--gt", type=Path, required=True, help="Path to ground-truth KITTI poses (.txt)")
    parser.add_argument("--pred", type=Path, required=True, help="Path to predicted KITTI poses (.txt)")
    parser.add_argument("--per-frame", type=Path, default=None, help="Optional per_frame.csv path")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON file")
    args = parser.parse_args(argv)

    gt_poses = load_kitti_poses(args.gt)
    pred_poses = load_kitti_poses(args.pred)

    records: list[dict[str, Any]] = []
    if args.per_frame is not None and args.per_frame.exists():
        with args.per_frame.open("r", encoding="utf-8", newline="") as f_csv:
            reader = csv.DictReader(f_csv)
            records = list(reader)

    summary = summarize_diagnostics(gt_poses, pred_poses, per_frame_records=records)
    print(json.dumps(summary, indent=2))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

