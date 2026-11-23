#!/usr/bin/env python3
"""Generate publication-quality Pareto tradeoff, error curve, and Hessian diagnostic plots.

Implements FR-27 (docs/PROJECT_DEFINITION.md §5.1 & docs/TASK.md §2 Phase 5.5b & §4.2):
    - `tradeoff.png`   : Runtime [ms/frame] vs. ATE RMSE [m] & RPE r_err [deg/100m] Pareto frontier
    - `error_curve.png`: Per-frame ATE RMSE [m] & step RPE [m] curves from `per_frame.csv`
    - `hessian.png`    : Per-frame Hessian condition number `cond(H)` (log scale) & inlier count

Usage:
    python scripts/plot_pareto.py --runs experiments/cmp_seq09_*/metrics.json --out experiments/tradeoff.png
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Consistent color & marker palette per method family
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "M1_baseline": {"color": "#2c3e50", "marker": "o", "label": "M1 (Baseline)"},
    "M2_mask_only": {"color": "#e74c3c", "marker": "s", "label": "M2-mask (Blind)"},
    "M2_hard_temporal": {"color": "#f39c12", "marker": "^", "label": "M2 (Selective)"},
    "M2b_soft_weight": {"color": "#2980b9", "marker": "D", "label": "M2b (Soft-W)"},
    "M3_motion_comp": {"color": "#27ae60", "marker": "*", "label": "M3 (Hybrid ICP)"},
}
FALLBACK_COLORS: tuple[str, ...] = ("#8e44ad", "#16a085", "#d35400", "#7f8c8d", "#c0392b")


def resolve_metric_files(run_patterns: Sequence[str]) -> list[Path]:
    """Expand glob patterns and directory paths into a sorted list of `metrics.json` paths.

    Args:
        run_patterns: Sequence of file paths, run directories, or glob patterns.

    Returns:
        Deduplicated list of existing `metrics.json` `Path` objects.
    """
    resolved: list[Path] = []
    seen: set[Path] = set()
    for pat in run_patterns:
        matches = sorted(glob.glob(pat))
        candidates = [Path(m) for m in matches] if matches else [Path(pat)]
        for p in candidates:
            mp = (p / "metrics.json") if p.is_dir() else p
            if mp.is_file():
                key = mp.resolve()
                if key not in seen:
                    seen.add(key)
                    resolved.append(mp)
    return resolved


def load_run_bundle(metrics_path: Path) -> dict[str, Any]:
    """Load `metrics.json` and optional sibling `per_frame.csv` for a single experiment run.

    Args:
        metrics_path: Path to an experiment's `metrics.json`.

    Returns:
        Dict with keys `name`, `method`, `metrics_path`, `metrics`, and `per_frame`.
    """
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    method = str(metrics.get("method", metrics_path.parent.name))
    per_frame_path = metrics_path.parent / "per_frame.csv"
    per_frame: dict[str, np.ndarray] = {}

    if per_frame_path.is_file():
        with per_frame_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            for col in ("frame_idx", "ate_rmse_so_far", "rpe_step_m", "hessian_cond", "inliers", "t_total_ms"):
                if col in rows[0]:
                    vals = []
                    for r in rows:
                        try:
                            vals.append(float(r[col]))
                        except (TypeError, ValueError):
                            vals.append(float("nan"))
                    per_frame[col] = np.asarray(vals, dtype=np.float64)

    return {
        "name": metrics_path.parent.name,
        "method": method,
        "metrics_path": metrics_path,
        "metrics": metrics,
        "per_frame": per_frame,
    }


def _style_for(method: str, idx: int) -> dict[str, Any]:
    if method in METHOD_STYLES:
        return METHOD_STYLES[method]
    return {
        "color": FALLBACK_COLORS[idx % len(FALLBACK_COLORS)],
        "marker": "o",
        "label": method,
    }


def compute_pareto_frontier(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Return sorted indices of Pareto-optimal points minimizing both `x` (runtime) and `y` (error).

    Args:
        xs: `(N,)` float array of x-values (lower is better).
        ys: `(N,)` float array of y-values (lower is better).

    Returns:
        1-D int array of indices along the Pareto frontier ordered by increasing `x`.
    """
    order = np.argsort(xs)
    frontier: list[int] = []
    best_y = float("inf")
    for idx in order:
        if np.isfinite(xs[idx]) and np.isfinite(ys[idx]) and ys[idx] < best_y:
            frontier.append(int(idx))
            best_y = float(ys[idx])
    return np.asarray(frontier, dtype=np.int64)


def plot_tradeoff(runs: Sequence[dict[str, Any]], out_path: Path) -> None:
    """Save `tradeoff.png`: Runtime [ms/frame] vs. ATE RMSE [m] & RPE r_err [deg/100m] Pareto plot.

    Args:
        runs: Loaded experiment bundles from `load_run_bundle`.
        out_path: Output PNG file path.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)

    times = np.array([float(r["metrics"].get("runtime", {}).get("mean_total_ms", np.nan)) for r in runs])
    ates = np.array([float(r["metrics"].get("ate", {}).get("rmse", np.nan)) for r in runs])
    rerrs = np.array([float(r["metrics"].get("rpe", {}).get("r_err", np.nan)) for r in runs])

    for panel_ax, y_vals, ylabel, title in (
        (ax1, ates, "ATE RMSE [m] (lower is better)", "Accuracy vs. Runtime Pareto (ATE)"),
        (ax2, rerrs, "RPE Rotation Error r_err [deg/100m]", "Rotation Drift vs. Runtime Pareto (r_err)"),
    ):
        for i, r in enumerate(runs):
            if not (np.isfinite(times[i]) and np.isfinite(y_vals[i])):
                continue
            st = _style_for(r["method"], i)
            msize = 160 if st["marker"] == "*" else 95
            panel_ax.scatter(
                times[i],
                y_vals[i],
                c=st["color"],
                marker=st["marker"],
                s=msize,
                zorder=4,
                edgecolors="white",
                linewidths=0.8,
                label=st["label"],
            )
            panel_ax.annotate(
                st["label"],
                (times[i], y_vals[i]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.5,
                color=st["color"],
                fontweight="bold",
            )

        front = compute_pareto_frontier(times, y_vals)
        if len(front) >= 2:
            panel_ax.plot(
                times[front],
                y_vals[front],
                linestyle="--",
                color="#34495e",
                linewidth=1.4,
                alpha=0.75,
                label="Pareto Frontier",
                zorder=3,
            )

        panel_ax.set_xlabel("Mean Runtime [ms / frame] (lower is faster)")
        panel_ax.set_ylabel(ylabel)
        panel_ax.set_title(title)
        panel_ax.grid(True, linestyle=":", alpha=0.55)
        panel_ax.legend(loc="best", fontsize=8.5, frameon=True)

    fig.suptitle("Semantic-Aware Stereo VO — Accuracy vs. Runtime Trade-off", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_error_curves(runs: Sequence[dict[str, Any]], out_path: Path) -> None:
    """Save `error_curve.png`: Per-frame ATE RMSE [m] & step RPE [m] curves.

    Args:
        runs: Loaded experiment bundles containing `per_frame` arrays.
        out_path: Output PNG file path.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, dpi=200)
    plotted_any = False

    for i, r in enumerate(runs):
        pf = r["per_frame"]
        if "frame_idx" not in pf:
            continue
        frames = pf["frame_idx"]
        st = _style_for(r["method"], i)
        if "ate_rmse_so_far" in pf:
            ax1.plot(frames, pf["ate_rmse_so_far"], color=st["color"], linewidth=1.8, label=st["label"])
            plotted_any = True
        if "rpe_step_m" in pf:
            ax2.plot(frames, pf["rpe_step_m"], color=st["color"], linewidth=1.3, alpha=0.85, label=st["label"])

    ax1.set_ylabel("Cumulative ATE RMSE [m]")
    ax1.set_title("Per-Frame Trajectory Error Evolution")
    ax1.grid(True, linestyle=":", alpha=0.55)
    if plotted_any:
        ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("Step Translation RPE [m]")
    ax2.grid(True, linestyle=":", alpha=0.55)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_hessian_and_inliers(runs: Sequence[dict[str, Any]], out_path: Path) -> None:
    """Save `hessian.png`: Per-frame Hessian conditioning `cond(H)` (log scale) & active inliers.

    Args:
        runs: Loaded experiment bundles containing `per_frame` arrays.
        out_path: Output PNG file path.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, dpi=200)
    plotted_any = False

    for i, r in enumerate(runs):
        pf = r["per_frame"]
        if "frame_idx" not in pf:
            continue
        frames = pf["frame_idx"]
        st = _style_for(r["method"], i)
        if "hessian_cond" in pf:
            h_vals = np.clip(pf["hessian_cond"], 1.0, 1e6)
            ax1.semilogy(frames, h_vals, color=st["color"], linewidth=1.5, alpha=0.9, label=st["label"])
            plotted_any = True
        if "inliers" in pf:
            ax2.plot(frames, pf["inliers"], color=st["color"], linewidth=1.5, alpha=0.9, label=st["label"])

    ax1.set_ylabel("Hessian Condition Number cond(H) [log]")
    ax1.set_title("Bundle Adjustment Conditioning & Feature Inlier Diagnostics")
    ax1.grid(True, which="both", linestyle=":", alpha=0.55)
    if plotted_any:
        ax1.legend(loc="upper right", fontsize=8.5, ncol=2)

    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("Active Inliers / Frame")
    ax2.grid(True, linestyle=":", alpha=0.55)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `scripts/plot_pareto.py`."""
    p = argparse.ArgumentParser(
        prog="plot_pareto.py",
        description="Generate Pareto tradeoff, error curve, and Hessian diagnostic plots (FR-27).",
    )
    p.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Paths or glob patterns to metrics.json files or experiment directories.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/tradeoff.png"),
        help="Output path for the Pareto tradeoff plot (`tradeoff.png`).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory for `error_curve.png` and `hessian.png` (defaults to --out parent).",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    metric_files = resolve_metric_files(args.runs)
    if not metric_files:
        print(f"[ERROR] No metrics.json files found matching: {args.runs}")
        return 2

    runs = [load_run_bundle(mp) for mp in metric_files]
    out_dir = args.out_dir if args.out_dir is not None else args.out.parent
    tradeoff_path = args.out
    error_path = out_dir / "error_curve.png"
    hessian_path = out_dir / "hessian.png"

    plot_tradeoff(runs, tradeoff_path)
    plot_error_curves(runs, error_path)
    plot_hessian_and_inliers(runs, hessian_path)

    print(f"[OK] Loaded {len(runs)} runs:")
    print(f"  - Pareto tradeoff : {tradeoff_path}")
    print(f"  - Error curves    : {error_path}")
    print(f"  - Hessian/inliers : {hessian_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
