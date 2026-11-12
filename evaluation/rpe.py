"""Relative Pose Error (RPE) and KITTI Odometry segment drift (t_err [%], r_err [deg/100m]).

Implements FR-24 & G2 (docs/PROJECT_DEFINITION.md §5.1 & §6.3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence, Tuple

import numpy as np

KITTI_SEGMENT_LENGTHS: Tuple[float, ...] = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0)


def rotation_error_deg(R_err: np.ndarray) -> float:
    """Compute geodesic rotation angle in degrees from a 3x3 rotation matrix `R_err`.

    Args:
        R_err: `3x3` rotation error matrix `ΔR_gt^T @ ΔR_pred`.

    Returns:
        Rotation error angle in degrees `[0, 180]`.
    """
    trace_val = float(np.trace(R_err))
    cos_angle = np.clip((trace_val - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def trajectory_distances(poses: np.ndarray) -> np.ndarray:
    """Compute cumulative path distance in meters along a sequence of `(N, 4, 4)` poses.

    Args:
        poses: `(N, 4, 4)` pose array.

    Returns:
        1-D float64 array of shape `(N,)` starting at `0.0`.
    """
    diffs = np.diff(poses[:, :3, 3], axis=0)
    step_dists = np.linalg.norm(diffs, axis=1)
    return np.concatenate(([0.0], np.cumsum(step_dists)))


def compute_rpe(
    gt_poses: np.ndarray,
    pred_poses: np.ndarray,
    delta_frames: int = 1,
    segment_lengths: Sequence[float] = KITTI_SEGMENT_LENGTHS,
) -> dict[str, Any]:
    """Compute Relative Pose Error (RPE) per frame step and KITTI segment lengths (FR-24).

    Evaluates on the unaligned trajectories in KITTI camera coordinates (`cam0`) per
    `PROJECT_DEFINITION.md §6.3`.

    Args:
        gt_poses: Ground-truth `(N, 4, 4)` `SE(3)` poses.
        pred_poses: Predicted `(N, 4, 4)` `SE(3)` poses.
        delta_frames: Frame interval `Δ` for frame-step RPE (`default = 1`).
        segment_lengths: KITTI segment lengths in meters (`default = 100..800m`).

    Returns:
        Dictionary containing:
            - `t_err`: KITTI translational drift in `%` (or step-normalized `%` if path `< min(segment_lengths)`)
            - `r_err`: KITTI rotational drift in `deg/100m`
            - `trans_rmse`, `trans_mean`, `trans_median`, `trans_std` (frame-step RPE in meters)
            - `rot_rmse`, `rot_mean`, `rot_median`, `rot_std` (frame-step RPE in degrees)
            - `num_pairs`, `num_kitti_segments`
            - `per_frame_trans` (`(N,)` float64 array, `0.0` at frame 0)
            - `per_frame_rot` (`(N,)` float64 array, `0.0` at frame 0)

    Raises:
        ValueError: If `gt_poses` and `pred_poses` shapes do not match or `N < 2`.
    """
    gt = np.asarray(gt_poses, dtype=np.float64)
    pred = np.asarray(pred_poses, dtype=np.float64)
    if gt.shape != pred.shape or gt.ndim != 3 or gt.shape[1:] != (4, 4):
        raise ValueError(f"Expected matching (N, 4, 4) pose arrays, got {gt.shape} vs {pred.shape}")

    n = gt.shape[0]
    if n < 2:
        raise ValueError(f"RPE requires at least 2 poses, got N={n}")

    step = max(1, min(int(delta_frames), n - 1))
    trans_errors: list[float] = []
    rot_errors: list[float] = []

    for i in range(n - step):
        dG = np.linalg.inv(gt[i]) @ gt[i + step]
        dP = np.linalg.inv(pred[i]) @ pred[i + step]
        E = np.linalg.inv(dG) @ dP
        t_e = float(np.linalg.norm(E[:3, 3]))
        r_e = rotation_error_deg(E[:3, :3])
        trans_errors.append(t_e)
        rot_errors.append(r_e)

    trans_arr = np.asarray(trans_errors, dtype=np.float64)
    rot_arr = np.asarray(rot_errors, dtype=np.float64)

    # Per-frame 1-step RPE arrays of length N (padded with 0.0 at index 0) for per_frame.csv (IR-3)
    per_frame_trans = np.zeros(n, dtype=np.float64)
    per_frame_rot = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        dG1 = np.linalg.inv(gt[i]) @ gt[i + 1]
        dP1 = np.linalg.inv(pred[i]) @ pred[i + 1]
        E1 = np.linalg.inv(dG1) @ dP1
        per_frame_trans[i + 1] = float(np.linalg.norm(E1[:3, 3]))
        per_frame_rot[i + 1] = rotation_error_deg(E1[:3, :3])

    # KITTI devkit segment evaluation over 100m..800m
    cum_dist = trajectory_distances(gt)
    total_dist = float(cum_dist[-1])
    kitti_t_pct: list[float] = []
    kitti_r_deg100: list[float] = []

    stride = max(1, min(10, n // 20))
    for i in range(0, n, stride):
        for seg_len in segment_lengths:
            target_d = cum_dist[i] + float(seg_len)
            j = int(np.searchsorted(cum_dist, target_d, side="left"))
            if j < n:
                actual_len = float(cum_dist[j] - cum_dist[i])
                if actual_len > 1e-6:
                    dG = np.linalg.inv(gt[i]) @ gt[j]
                    dP = np.linalg.inv(pred[i]) @ pred[j]
                    E = np.linalg.inv(dG) @ dP
                    t_e = float(np.linalg.norm(E[:3, 3]))
                    r_e = rotation_error_deg(E[:3, :3])
                    kitti_t_pct.append((t_e / actual_len) * 100.0)
                    kitti_r_deg100.append((r_e / actual_len) * 100.0)

    if kitti_t_pct:
        t_err_pct = float(np.mean(kitti_t_pct))
        r_err_deg100 = float(np.mean(kitti_r_deg100))
    elif total_dist > 1e-6:
        # Short sequence fallback (< 100m): normalize cumulative step error by total path length
        t_err_pct = float((np.sum(per_frame_trans) / total_dist) * 100.0)
        r_err_deg100 = float((np.sum(per_frame_rot) / total_dist) * 100.0)
    else:
        t_err_pct = float(np.mean(trans_arr))
        r_err_deg100 = float(np.mean(rot_arr))

    return {
        "t_err": t_err_pct,
        "r_err": r_err_deg100,
        "trans_rmse": float(np.sqrt(np.mean(trans_arr**2))),
        "trans_mean": float(np.mean(trans_arr)),
        "trans_median": float(np.median(trans_arr)),
        "trans_std": float(np.std(trans_arr)),
        "rot_rmse": float(np.sqrt(np.mean(rot_arr**2))),
        "rot_mean": float(np.mean(rot_arr)),
        "rot_median": float(np.median(rot_arr)),
        "rot_std": float(np.std(rot_arr)),
        "delta_frames": int(step),
        "total_distance_m": total_dist,
        "num_pairs": int(len(trans_arr)),
        "num_kitti_segments": int(len(kitti_t_pct)),
        "per_frame_trans": per_frame_trans,
        "per_frame_rot": per_frame_rot,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python -m evaluation.rpe`."""
    parser = argparse.ArgumentParser(description="Compute Relative Pose Error (RPE) and KITTI t_err/r_err.")
    parser.add_argument("--gt", type=Path, required=True, help="Path to ground-truth KITTI poses (.txt)")
    parser.add_argument("--pred", type=Path, required=True, help="Path to predicted KITTI poses (.txt)")
    parser.add_argument(
        "--delta",
        type=int,
        default=1,
        help="Frame interval delta for step RPE (KITTI 100..800m segments are always computed when length >= 100m)",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON file")
    args = parser.parse_args(argv)

    from stereo_vo.dataset import load_kitti_poses

    gt_poses = load_kitti_poses(args.gt)
    pred_poses = load_kitti_poses(args.pred)
    res = compute_rpe(gt_poses, pred_poses, delta_frames=args.delta)

    summary = {k: v for k, v in res.items() if k not in ("per_frame_trans", "per_frame_rot")}
    print(json.dumps(summary, indent=2))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
