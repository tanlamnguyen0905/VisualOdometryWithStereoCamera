#!/usr/bin/env python3
"""Generate publication-quality Pareto tradeoff, error curve, and Hessian diagnostic plots.

Produces three figures from completed run directories (`docs/PROJECT_DEFINITION.md §3.4`):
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
    "M1_baseline": {"color": "#7f8c8d", "marker": "o", "label": "M1 (Baseline)"},
    "M2_mask_only": {"color": "#e74c3c", "marker": "s", "label": "M2-mask (Blind)"},
    "M2_hard_temporal": {"color": "#f39c12", "marker": "^", "label": "M2 (Selective)"},
    "M2b_soft_weight": {"color": "#2980b9", "marker": "D", "label": "M2b (Soft-W)"},
    "M3_motion_comp": {"color": "#27ae60", "marker": "*", "label": "M3 (Orig ICP)"},
    "M1_stereo_ba": {"color": "#34495e", "marker": "o", "label": "M1 + Stereo BA"},
    "M2_mask_stereo_ba": {"color": "#c0392b", "marker": "s", "label": "M2-mask + Stereo BA"},
    "M2_hard_stereo_ba": {"color": "#d35400", "marker": "^", "label": "M2 + Stereo BA"},
    "M2b_soft_stereo_ba": {"color": "#2980b9", "marker": "D", "label": "M2b + Stereo BA"},
    "M3_R5_stereo_ba": {"color": "#16a085", "marker": "P", "label": "M3_R5 + Stereo BA"},
    "M3_R6_stereo_consistent": {"color": "#1e8449", "marker": "*", "label": "M3_R6 (Final)"},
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


def plot_summary_from_csv(
    stereo_csv: Path,
    out_dir: Path,
    baseline_csv: Path | None = None,
) -> list[Path]:
    """Generate 300-DPI KITTI 00-10 summary figures from consolidated benchmark CSVs."""
    rows: list[dict[str, str]] = []
    if baseline_csv is not None and baseline_csv.is_file():
        with baseline_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("method") in ("M1_baseline", "M3_motion_comp"):
                    rows.append(r)
    with stereo_csv.open("r", encoding="utf-8", newline="") as f:
        rows.extend(csv.DictReader(f))

    order = [
        "M1_baseline",
        "M3_motion_comp",
        "M1_stereo_ba",
        "M2_mask_stereo_ba",
        "M2_hard_stereo_ba",
        "M2b_soft_stereo_ba",
        "M3_R5_stereo_ba",
        "M3_R6_stereo_consistent",
    ]
    present = [m for m in order if any(r["method"] == m for r in rows)]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1) Urban 10-seq progression (ATE RMSE & RPE r_err)
    urban_ate, urban_rerr, labels, colors = [], [], [], []
    for i, m in enumerate(present):
        m_rows = [r for r in rows if r["method"] == m and str(r["sequence"]).zfill(2) != "01"]
        urban_ate.append(float(np.mean([float(r["ate_rmse_m"]) for r in m_rows])))
        urban_rerr.append(float(np.mean([float(r["rpe_r_err_deg_100m"]) for r in m_rows])))
        st = _style_for(m, i)
        labels.append(st["label"])
        colors.append(st["color"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=300)
    x = np.arange(len(present))
    b1 = ax1.bar(x, urban_ate, color=colors, edgecolor="black", linewidth=0.6, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mean Urban ATE RMSE [m] ↓")
    ax1.set_title("10-Sequence Urban ATE Progression (KITTI 00, 02–10)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    for bar, val in zip(b1, urban_ate):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    b2 = ax2.bar(x, urban_rerr, color=colors, edgecolor="black", linewidth=0.6, alpha=0.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean Urban RPE r_err [deg/100m] ↓")
    ax2.set_title("10-Sequence Urban Rotational Drift Progression")
    ax2.set_ylim(0.80, max(urban_rerr) + 0.04)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    for bar, val in zip(b2, urban_rerr):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    p1 = out_dir / "urban_ate_progression.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2) Dynamic-heavy Seq 07 comparison (ATE, t_err, r_err)
    seq07_methods = [m for m in present if m != "M1_baseline"]
    s07_ate, s07_terr, s07_rerr, s07_lbl, s07_col = [], [], [], [], []
    for i, m in enumerate(seq07_methods):
        mr = next((r for r in rows if r["method"] == m and str(r["sequence"]).zfill(2) == "07"), None)
        if mr is None:
            continue
        s07_ate.append(float(mr["ate_rmse_m"]))
        s07_terr.append(float(mr["rpe_t_err_pct"]))
        s07_rerr.append(float(mr["rpe_r_err_deg_100m"]))
        st = _style_for(m, i)
        s07_lbl.append(st["label"])
        s07_col.append(st["color"])

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=300)
    x7 = np.arange(len(s07_lbl))
    for ax, vals, title, fmt in [
        (axes[0], s07_ate, "Seq 07 ATE RMSE [m] ↓", "{:.2f}"),
        (axes[1], s07_terr, "Seq 07 RPE t_err [%] ↓", "{:.2f}"),
        (axes[2], s07_rerr, "Seq 07 RPE r_err [deg/100m] ↓", "{:.3f}"),
    ]:
        bars = ax.bar(x7, vals, color=s07_col, edgecolor="black", linewidth=0.6, alpha=0.92)
        ax.set_xticks(x7)
        ax.set_xticklabels(s07_lbl, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        offset = max(vals) * 0.02
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + offset, fmt.format(val), ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("Dynamic-Heavy Urban Benchmark: KITTI Seq 07 (1,101 Frames)", fontsize=11.5, y=1.02)
    fig.tight_layout()
    p2 = out_dir / "seq07_dynamic_comparison.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3) Per-sequence ATE grouped bar across 10 urban sequences
    cmp_methods = [
        m for m in ("M1_baseline", "M1_stereo_ba", "M2b_soft_stereo_ba", "M3_R5_stereo_ba", "M3_R6_stereo_consistent")
        if m in present
    ]
    urban_seqs = ["00", "02", "03", "04", "05", "06", "07", "08", "09", "10"]
    fig, ax = plt.subplots(figsize=(13.0, 5.0), dpi=300)
    xs = np.arange(len(urban_seqs))
    w = 0.8 / max(1, len(cmp_methods))
    for idx, m in enumerate(cmp_methods):
        st = _style_for(m, idx)
        vals = [
            float(next(r["ate_rmse_m"] for r in rows if r["method"] == m and str(r["sequence"]).zfill(2) == s))
            for s in urban_seqs
        ]
        ax.bar(xs + (idx - (len(cmp_methods) - 1) / 2) * w, vals, width=w, color=st["color"], label=st["label"], edgecolor="black", linewidth=0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Seq {s}" for s in urban_seqs], fontsize=9)
    ax.set_ylabel("ATE RMSE [m] ↓")
    ax.set_title("Per-Sequence Urban ATE Comparison (KITTI 00, 02–10)")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    fig.tight_layout()
    p3 = out_dir / "per_seq_ate_comparison.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    return saved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `scripts/plot_pareto.py`."""
    p = argparse.ArgumentParser(
        prog="plot_pareto.py",
        description="Generate Pareto tradeoff, error curve, Hessian, and KITTI summary plots.",
    )
    p.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Paths or glob patterns to metrics.json files or experiment directories.",
    )
    p.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Consolidated KITTI benchmark CSV (e.g. result_stereo_ba.csv) to generate summary figures.",
    )
    p.add_argument(
        "--baseline-csv",
        type=Path,
        default=None,
        help="Optional baseline CSV (e.g. result_new.csv) to include M1_baseline/M3_motion_comp reference bars.",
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
        help="Optional directory for output figures (defaults to --out parent).",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    out_dir = args.out_dir if args.out_dir is not None else args.out.parent

    if args.summary_csv is not None:
        saved = plot_summary_from_csv(args.summary_csv, out_dir, baseline_csv=args.baseline_csv)
        print(f"[OK] Generated {len(saved)} summary figures in {out_dir}:")
        for p in saved:
            print(f"  - {p}")
        if not args.runs:
            return 0

    if not args.runs:
        print("[ERROR] Provide either --runs or --summary-csv.")
        return 2

    metric_files = resolve_metric_files(args.runs)
    if not metric_files:
        print(f"[ERROR] No metrics.json files found matching: {args.runs}")
        return 2

    runs = [load_run_bundle(mp) for mp in metric_files]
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
