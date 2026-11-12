"""Absolute Trajectory Error (ATE) computation with Umeyama SE(3) / Sim(3) alignment.

Implements FR-23 & G2 (docs/PROJECT_DEFINITION.md §5.1 & §6.3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Tuple

import numpy as np


def umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute optimal Umeyama SE(3) or Sim(3) alignment from `src` points to `dst` points.

    Finds rotation `R in SO(3)`, translation `t in R^3`, and scale `s > 0` (`s = 1.0` when
    `with_scale=False`) minimizing `sum_i || (s * R @ src[i] + t) - dst[i] ||^2`.

    Args:
        src: Source 3D point array of shape `(N, 3)` (predicted camera centers).
        dst: Destination 3D point array of shape `(N, 3)` (ground-truth camera centers).
        with_scale: If True, estimate similarity scale `s` (`Sim(3)`); else fix `s = 1.0` (`SE(3)`).

    Returns:
        Tuple `(R, t, scale)` where `R` is `(3, 3)`, `t` is `(3,)`, and `scale` is float.

    Raises:
        ValueError: If shapes do not match `(N, 3)` or `N < 3`.
    """
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    if src_arr.ndim != 2 or src_arr.shape[1] != 3 or src_arr.shape != dst_arr.shape:
        raise ValueError(f"Expected matching (N, 3) arrays, got {src_arr.shape} and {dst_arr.shape}")

    n = src_arr.shape[0]
    if n < 3:
        raise ValueError(f"Umeyama alignment requires at least 3 poses, got N={n}")

    mu_src = src_arr.mean(axis=0)
    mu_dst = dst_arr.mean(axis=0)

    src_centered = src_arr - mu_src
    dst_centered = dst_arr - mu_dst

    # Covariance matrix Sigma = (1/N) * dst_centered^T @ src_centered
    cov = (dst_centered.T @ src_centered) / float(n)
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0

    R = U @ S @ Vt

    if with_scale:
        var_src = float(np.mean(np.sum(src_centered**2, axis=1)))
        if var_src > 1e-12:
            scale = float(np.sum(D * np.diag(S)) / var_src)
        else:
            scale = 1.0
    else:
        scale = 1.0

    t = mu_dst - scale * (R @ mu_src)
    return R, t, scale


def compute_ate(
    gt_poses: np.ndarray,
    pred_poses: np.ndarray,
    align: str = "se3",
) -> dict[str, Any]:
    """Compute Absolute Trajectory Error (ATE) statistics between GT and predicted trajectories (FR-23).

    Args:
        gt_poses: Ground-truth `SE(3)` poses of shape `(N, 4, 4)`.
        pred_poses: Predicted `SE(3)` poses of shape `(N, 4, 4)`.
        align: Alignment mode in `{"none", "se3", "sim3"}` (default `"se3"`).

    Returns:
        Dictionary with keys:
            - `rmse`, `mean`, `median`, `std`, `max`, `min` (in meters)
            - `scale` (float), `aligned_with_scale` (bool), `align_mode` (str)
            - `num_poses` (int)
            - `per_frame_errors` (1-D float64 ndarray of length `N`)
            - `aligned_positions` (`(N, 3)` float64 ndarray)

    Raises:
        ValueError: If pose array shapes disagree or `align` mode is invalid.
    """
    align_mode = align.lower().strip()
    if align_mode not in ("none", "se3", "sim3"):
        raise ValueError(f"Invalid align mode {align!r}; expected 'none', 'se3', or 'sim3'")

    gt = np.asarray(gt_poses, dtype=np.float64)
    pred = np.asarray(pred_poses, dtype=np.float64)
    if gt.shape != pred.shape or gt.ndim != 3 or gt.shape[1:] != (4, 4):
        raise ValueError(f"Expected matching (N, 4, 4) pose arrays, got {gt.shape} vs {pred.shape}")

    n = gt.shape[0]
    if n == 0:
        raise ValueError("Cannot compute ATE on empty trajectory")

    if align_mode == "none":
        # Zero both trajectories at frame 0 (T_0 = I) per PROJECT_DEFINITION.md §6.3
        gt_zeroed = np.einsum("ij,njk->nik", np.linalg.inv(gt[0]), gt)
        pred_zeroed = np.einsum("ij,njk->nik", np.linalg.inv(pred[0]), pred)
        gt_xyz = gt_zeroed[:, :3, 3]
        pred_aligned = pred_zeroed[:, :3, 3]
        scale = 1.0
    else:
        gt_xyz = gt[:, :3, 3]
        pred_xyz = pred[:, :3, 3]
        with_scale = align_mode == "sim3"
        if n >= 3:
            R, t, scale = umeyama_alignment(pred_xyz, gt_xyz, with_scale=with_scale)
            pred_aligned = (scale * (pred_xyz @ R.T)) + t
        else:
            t = gt_xyz[0] - pred_xyz[0]
            pred_aligned = pred_xyz + t
            scale = 1.0

    errors = np.linalg.norm(gt_xyz - pred_aligned, axis=1)
    rmse = float(np.sqrt(np.mean(errors**2)))

    return {
        "rmse": rmse,
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std": float(np.std(errors)),
        "max": float(np.max(errors)),
        "min": float(np.min(errors)),
        "scale": float(scale),
        "aligned_with_scale": bool(align_mode == "sim3"),
        "align_mode": align_mode,
        "num_poses": int(n),
        "per_frame_errors": errors,
        "aligned_positions": pred_aligned,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python -m evaluation.ate`."""
    parser = argparse.ArgumentParser(description="Compute Absolute Trajectory Error (ATE).")
    parser.add_argument("--gt", type=Path, required=True, help="Path to ground-truth KITTI poses (.txt)")
    parser.add_argument("--pred", type=Path, required=True, help="Path to predicted KITTI poses (.txt)")
    parser.add_argument(
        "--align",
        choices=("none", "se3", "sim3"),
        default="se3",
        help="Trajectory alignment mode (default: se3)",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON file")
    args = parser.parse_args(argv)

    from stereo_vo.dataset import load_kitti_poses

    gt_poses = load_kitti_poses(args.gt)
    pred_poses = load_kitti_poses(args.pred)
    res = compute_ate(gt_poses, pred_poses, align=args.align)

    summary = {k: v for k, v in res.items() if k not in ("per_frame_errors", "aligned_positions")}
    print(json.dumps(summary, indent=2))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

