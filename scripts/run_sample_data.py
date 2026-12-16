"""Run one or more Stereo VO methods on small KITTI sample slices defined in `configs/datatest.yaml`.

Reuses the fair-comparison pipeline settings and mask caching from `scripts/run_kitti_00_10.py`,
writes per-run artifacts under `experiments/run_sample/`, and exports a consolidated CSV file into
`experiments/run_sample/result_sample.csv` by default.

Usage:
    # Run all 5 methods on all sample slices in configs/datatest.yaml
    .venv\\Scripts\\python.exe scripts\\run_sample_data.py

    # Run a single method or subset (full tag or short alias)
    .venv\\Scripts\\python.exe scripts\\run_sample_data.py --methods M1 M3
    .venv\\Scripts\\python.exe scripts\\run_sample_data.py --methods m2_hard_temporal --seqs 04 07

    # Custom data config or CSV output path
    .venv\\Scripts\\python.exe scripts\\run_sample_data.py --data-config configs/datatest.yaml --csv experiments/run_sample/custom.csv --overwrite
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".pytest_cache" / "ultralytics"))

from main import load_config
from scripts.run_kitti_00_10 import (
    CSV_FIELDS,
    METHODS,
    _prevent_windows_throttle,
    _restore_windows_sleep,
    enforce_fair_config,
    ensure_masks,
)
from stereo_vo.dataset import KittiStereoSequence
from stereo_vo.pipeline import StereoVOPipeline

DEFAULT_DATA_CONFIG = ROOT / "configs" / "datatest.yaml"
DEFAULT_OUT_ROOT = ROOT / "experiments" / "run_sample"
DEFAULT_RESULT_CSV = DEFAULT_OUT_ROOT / "result_sample.csv"

SAMPLE_CSV_FIELDS = ["sequence", "start_frame", *CSV_FIELDS[1:]]

METHOD_ALIASES = {
    "m1": "m1_baseline",
    "m1_baseline": "m1_baseline",
    "m2-mask": "m2_mask_only",
    "m2_mask": "m2_mask_only",
    "m2_mask_only": "m2_mask_only",
    "m2": "m2_hard_temporal",
    "m2_hard_temporal": "m2_hard_temporal",
    "m2b": "m2b_soft_weight",
    "m2b_soft_weight": "m2b_soft_weight",
    "m3": "m3_motion_comp",
    "m3_motion_comp": "m3_motion_comp",
}


def _parse_list_field(value: Any, name: str) -> list[str]:
    """Accept either a YAML list or a comma-separated string."""
    if value is None:
        raise ValueError(f"Missing required field {name!r} in data config.")
    if isinstance(value, (list, tuple)):
        items = [str(x).strip() for x in value]
    elif isinstance(value, str):
        items = [x.strip() for x in value.split(",")]
    else:
        items = [str(value).strip()]
    items = [x for x in items if x != ""]
    if not items:
        raise ValueError(f"Field {name!r} in data config is empty.")
    return items


def _normalize_seq_id(raw: str) -> str:
    s = str(raw).strip()
    return s.zfill(2) if s.isdigit() else s


def load_sample_specs(data_config_path: Path) -> list[tuple[str, int, int]]:
    """Load `(seq_id, start_frame, num_frames)` tuples from `configs/datatest.yaml`."""
    if not data_config_path.exists():
        raise FileNotFoundError(f"Data config not found: {data_config_path}")
    raw = yaml.safe_load(data_config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML structure in {data_config_path}; expected a mapping.")

    seqs = [_normalize_seq_id(s) for s in _parse_list_field(raw.get("sequences"), "sequences")]
    starts = [int(x) for x in _parse_list_field(raw.get("start_frames"), "start_frames")]
    counts = [int(x) for x in _parse_list_field(raw.get("num_frames"), "num_frames")]

    if not (len(seqs) == len(starts) == len(counts)):
        raise ValueError(
            f"Length mismatch in {data_config_path}: "
            f"sequences={len(seqs)}, start_frames={len(starts)}, num_frames={len(counts)}"
        )

    specs: list[tuple[str, int, int]] = []
    for seq_id, start_f, n_frames in zip(seqs, starts, counts):
        if start_f < 0:
            raise ValueError(f"Seq {seq_id}: start_frame must be >= 0, got {start_f}")
        if n_frames <= 0:
            raise ValueError(f"Seq {seq_id}: num_frames must be > 0, got {n_frames}")
        specs.append((seq_id, start_f, n_frames))
    return specs


def resolve_methods(requested: list[str] | None) -> list[tuple[str, str, bool]]:
    """Resolve CLI method names/aliases into entries from `METHODS`."""
    if not requested:
        return list(METHODS)
    resolved_tags: list[str] = []
    for item in requested:
        key = item.strip().lower()
        if key not in METHOD_ALIASES:
            valid = ", ".join(m[0] for m in METHODS)
            raise ValueError(f"Unknown method {item!r}. Valid tags: {valid} (or M1, M2-mask, M2, M2b, M3).")
        tag = METHOD_ALIASES[key]
        if tag not in resolved_tags:
            resolved_tags.append(tag)
    by_tag = {m[0]: m for m in METHODS}
    return [by_tag[t] for t in resolved_tags]


def run_dir_name(seq_id: str, start_f: int, n_frames: int, tag: str) -> str:
    return f"seq{seq_id}_s{start_f}_n{n_frames}_{tag}"


def write_sample_csv(
    out_root: Path,
    result_csv: Path,
    specs: list[tuple[str, int, int]],
    selected_methods: list[tuple[str, str, bool]],
    in_memory_metrics: dict[tuple[str, int, int, str], dict[str, Any]] | None = None,
) -> int:
    """Write consolidated `result_csv` from in-memory run metrics and/or `metrics.json` files."""
    rows: list[dict[str, Any]] = []
    for seq_id, start_f, n_frames in specs:
        for tag, _, _ in selected_methods:
            d = (in_memory_metrics or {}).get((seq_id, start_f, n_frames, tag))
            if d is None:
                mp = out_root / run_dir_name(seq_id, start_f, n_frames, tag) / "metrics.json"
                if not mp.exists():
                    continue
                d = json.loads(mp.read_text(encoding="utf-8"))
            ate = d.get("ate", {})
            rpe = d.get("rpe", {})
            dg = d.get("diagnostics", {})
            rt = d.get("runtime", {})
            rows.append(
                {
                    "sequence": seq_id,
                    "start_frame": int(d.get("start_frame", start_f)),
                    "method": d.get("method", tag),
                    "num_frames": int(d.get("num_frames", n_frames)),
                    "ate_rmse_m": round(float(ate.get("rmse", 0.0)), 4),
                    "ate_mean_m": round(float(ate.get("mean", 0.0)), 4),
                    "ate_max_m": round(float(ate.get("max", 0.0)), 4),
                    "rpe_t_err_pct": round(float(rpe.get("t_err", 0.0)), 3),
                    "rpe_r_err_deg_100m": round(float(rpe.get("r_err", 0.0)), 3),
                    "rpe_trans_rmse_m": round(float(rpe.get("trans_rmse", 0.0)), 4),
                    "rpe_rot_rmse_deg": round(float(rpe.get("rot_rmse", 0.0)), 4),
                    "scale_drift": round(float(dg.get("scale_drift", 0.0)), 5),
                    "hessian_cond": round(float(dg.get("hessian_cond", 0.0)), 1),
                    "mean_inliers": round(float(dg.get("mean_inliers", 0.0)), 2),
                    "mask_ratio": round(float(dg.get("mask_ratio", 0.0)), 5),
                    "moving_ratio": round(float(dg.get("moving_ratio", 0.0)), 5),
                    "parked_kept": round(float(dg.get("parked_kept", 0.0)), 5),
                    "skip_ratio": round(float(dg.get("skip_ratio", 0.0)), 4),
                    "failure_rate_pct": round(float(dg.get("failure_rate", 0.0)) * 100.0, 2),
                    "mean_total_ms": round(float(rt.get("mean_ms", rt.get("mean_total_ms", 0.0))), 2),
                    "mean_fps": round(float(rt.get("fps", rt.get("mean_fps", 0.0))), 2),
                }
            )

    result_csv.parent.mkdir(parents=True, exist_ok=True)
    with result_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SAMPLE_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run one or more Stereo VO methods on KITTI sample slices defined in configs/datatest.yaml."
    )
    p.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_DATA_CONFIG,
        help="Path to sample data YAML config (default: configs/datatest.yaml)",
    )
    p.add_argument(
        "--seqs",
        nargs="+",
        default=None,
        help="Optional subset of sequence IDs from --data-config to run (e.g. 04 07)",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Methods to run (default: all 5). Accepts full tags or aliases: M1, M2-mask, M2, M2b, M3",
    )
    p.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=None,
        help="Optional custom YAML config paths to run instead of (or in addition to) --methods",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed locked across all methods (default: 42)",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for per-run artifacts (default: experiments/run_sample)",
    )
    p.add_argument(
        "--save-seq",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save per-sequence output artifacts (default: False; pass --save-seq / --no-save-seq)",
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_RESULT_CSV,
        help="Consolidated output CSV path (default: experiments/run_sample/result_sample.csv)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run even if matching metrics.json already exists",
    )
    return p.parse_args()


def _run_samples(args: argparse.Namespace) -> None:
    specs = load_sample_specs(args.data_config)
    if args.seqs:
        wanted = {_normalize_seq_id(s) for s in args.seqs}
        specs = [sp for sp in specs if sp[0] in wanted]
        if not specs:
            raise ValueError(f"No sequences in {args.data_config} matched --seqs {args.seqs}")

    selected_methods: list[tuple[str, str, bool]] = []
    cfgs: dict[str, dict[str, Any]] = {}
    if args.configs:
        if args.methods:
            for tag, cfg_rel, uses_sem in resolve_methods(args.methods):
                selected_methods.append((tag, cfg_rel, uses_sem))
                cfgs[tag] = enforce_fair_config(load_config(ROOT / cfg_rel), seed=args.seed)
        for cfg_path in args.configs:
            full_path = cfg_path if cfg_path.is_absolute() else (ROOT / cfg_path)
            loaded = enforce_fair_config(load_config(full_path), seed=args.seed)
            tag = str(loaded.get("method", full_path.stem)).strip()
            uses_sem = bool(loaded.get("semantic", {}).get("enabled", False))
            selected_methods.append((tag, str(full_path), uses_sem))
            cfgs[tag] = loaded
    else:
        selected_methods = resolve_methods(args.methods)
        cfgs = {
            tag: enforce_fair_config(load_config(ROOT / cfg_rel), seed=args.seed)
            for tag, cfg_rel, _ in selected_methods
        }

    out_root: Path = args.out_root
    result_csv: Path = args.csv
    out_root.mkdir(parents=True, exist_ok=True)
    result_csv.parent.mkdir(parents=True, exist_ok=True)

    # Resolve/clamp slice bounds against actual sequence lengths before running
    resolved_specs: list[tuple[str, int, int, KittiStereoSequence]] = []
    for seq_id, start_f, req_n in specs:
        seq_dir = ROOT / "data" / "sequences" / seq_id
        sequence = KittiStereoSequence(seq_dir)
        total = len(sequence)
        end_f = min(total, start_f + req_n)
        if end_f <= start_f:
            raise ValueError(
                f"Seq {seq_id}: invalid slice start_frame={start_f}, num_frames={req_n} "
                f"for sequence length {total}"
            )
        actual_n = end_f - start_f
        if actual_n != req_n:
            print(
                f"[WARN] Seq {seq_id}: clamped num_frames from {req_n} to {actual_n} "
                f"(sequence length={total}, start_frame={start_f}).",
                flush=True,
            )
        resolved_specs.append((seq_id, start_f, actual_n, sequence))

    csv_specs = [(seq_id, start_f, actual_n) for seq_id, start_f, actual_n, _ in resolved_specs]

    print("=== Fair Sample-Data Stereo VO Runner ===", flush=True)
    print(f"Data cfg : {args.data_config}", flush=True)
    print(
        "Slices   : " + ", ".join(f"{s}[{sf}:{sf + n}] ({n})" for s, sf, n in csv_specs),
        flush=True,
    )
    print(f"Methods  : {', '.join(m[0] for m in selected_methods)}", flush=True)
    print(f"Seed     : {args.seed}", flush=True)
    print(f"Output   : {out_root}  ->  {result_csv}", flush=True)

    t_all = time.perf_counter()
    in_memory_metrics: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for seq_id, start_f, actual_n, sequence in resolved_specs:
        end_f = start_f + actual_n

        pending_methods = []
        for tag, cfg_rel, uses_sem in selected_methods:
            out_dir = out_root / run_dir_name(seq_id, start_f, actual_n, tag)
            mp = out_dir / "metrics.json"
            if not args.overwrite and mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if int(m.get("num_frames", 0)) == actual_n and int(m.get("start_frame", 0)) == start_f:
                    continue
            pending_methods.append((tag, cfg_rel, uses_sem))

        if not pending_methods:
            print(f"[SKIP] Seq {seq_id} [{start_f}:{end_f}): selected methods already complete.", flush=True)
            continue

        mask_dirs: dict[str, Path] = {}
        for tag, _, uses_sem in pending_methods:
            if uses_sem:
                model_key = str(cfgs[tag].get("semantic", {}).get("model", "yolov8s-seg.pt"))
                if model_key not in mask_dirs:
                    mask_dirs[model_key] = ensure_masks(seq_id, sequence, cfgs[tag], start_f, end_f)

        for tag, _, uses_sem in pending_methods:
            out_dir = out_root / run_dir_name(seq_id, start_f, actual_n, tag) if args.save_seq else None
            t0 = time.perf_counter()
            print(f"[RUN] Seq {seq_id} [{start_f}:{end_f}) | {tag} ...", flush=True)
            model_key = str(cfgs[tag].get("semantic", {}).get("model", "yolov8s-seg.pt"))
            pipe = StereoVOPipeline(
                sequence=sequence,
                cfg=cfgs[tag],
                start_frame=start_f,
                end_frame=end_f,
                offline_masks_dir=mask_dirs[model_key] if uses_sem else None,
            )
            summary = pipe.run(output_dir=out_dir)
            m = summary.metrics
            in_memory_metrics[(seq_id, start_f, actual_n, tag)] = m
            dt = time.perf_counter() - t0
            n_done = write_sample_csv(out_root, result_csv, csv_specs, selected_methods, in_memory_metrics)
            print(
                f"  -> [{n_done}] ATE={m['ate']['rmse']:.4f}m | t_err={m['rpe']['t_err']:.3f}% | "
                f"r_err={m['rpe']['r_err']:.3f} | H={m['diagnostics']['hessian_cond']:.0f} | "
                f"inl={m['diagnostics']['mean_inliers']:.1f} | FPS={m['runtime']['fps']:.1f} ({dt:.1f}s)",
                flush=True,
            )
            del pipe, summary
            gc.collect()

    n_final = write_sample_csv(out_root, result_csv, csv_specs, selected_methods, in_memory_metrics)
    total_dt = time.perf_counter() - t_all
    print(f"[ALL DONE] {n_final} sample runs written to {result_csv} ({total_dt:.1f}s)", flush=True)


def main() -> None:
    args = parse_args()
    _prevent_windows_throttle()
    try:
        _run_samples(args)
    finally:
        _restore_windows_sleep()


if __name__ == "__main__":
    main()
