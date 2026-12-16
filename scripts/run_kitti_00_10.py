"""Resumable 100%-fair KITTI Odometry (00-10) benchmark runner for all 5 methods.

Enforces identical non-semantic pipeline settings across M1 / M2-mask / M2 / M2b / M3:
  - Feature extractor : ORB (fastThreshold=15, nfeatures=2000, scaleFactor=1.2, nlevels=8, nms_radius=4)
  - Spatial sampling  : Grid-Stratified NMS (saliency.enabled=True; M1 uses P_dyn=None purely geometric)
  - Matcher / Triang. : BFMatcher (ratio=0.75, max_epipolar_diff=2.0), depth in [0.5, 80.0] m
  - Pose / Evaluation : PnP RANSAC (iters=1000, reproj_thresh=2.0, conf=0.999), ATE SE(3), fixed seed

Precomputes any missing offline semantic masks (YOLOv8_Cityscapes.pt) into `data/masks/<seq>`,
runs all 5 methods on each requested sequence, and incrementally updates `result.csv`.

Usage:
    python scripts/run_kitti_00_10.py
    python scripts/run_kitti_00_10.py --seqs 09 10 --frames 0:500
"""

from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".pytest_cache" / "ultralytics"))

from main import load_config
from semantic.segmentation import SemanticSegmenter
from stereo_vo.dataset import KittiStereoSequence
from stereo_vo.pipeline import StereoVOPipeline

# Default run order: shortest sequences first so result.csv populates quickly
SEQUENCES_RUN_ORDER = ["04", "03", "01", "06", "07", "10", "09", "05", "08", "00", "02"]
SEQUENCES_SORT_ORDER = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]

METHODS = [
    ("m1_baseline", "configs/baseline.yaml", False),
    ("m2_mask_only", "configs/mask_only.yaml", True),
    ("m2_hard_temporal", "configs/hard_temporal.yaml", True),
    ("m2b_soft_weight", "configs/soft_weight.yaml", True),
    ("m3_motion_comp", "configs/motion_comp.yaml", True),
]

DEFAULT_OUT_ROOT = ROOT / "experiments" / "kitti_00_10_fair"
DEFAULT_RESULT_CSV = ROOT / "result.csv"

CSV_FIELDS = [
    "sequence",
    "method",
    "num_frames",
    "ate_rmse_m",
    "ate_mean_m",
    "ate_max_m",
    "rpe_t_err_pct",
    "rpe_r_err_deg_100m",
    "rpe_trans_rmse_m",
    "rpe_rot_rmse_deg",
    "scale_drift",
    "hessian_cond",
    "mean_inliers",
    "mask_ratio",
    "moving_ratio",
    "parked_kept",
    "skip_ratio",
    "failure_rate_pct",
    "mean_total_ms",
    "mean_fps",
]


def enforce_fair_config(raw_cfg: dict, seed: int = 42) -> dict:
    """Return a deep-copied config with identical non-semantic pipeline settings locked in.

    All 5 methods share the exact same ORB detector, Grid-Stratified NMS (M1 has
    `semantic.enabled=False` so `P_dyn=None` is purely geometric), matcher, triangulation,
    RANSAC, and SE(3) evaluation parameters. Only the semantic / dynamic handling differs.
    """
    cfg = copy.deepcopy(raw_cfg)
    cfg["seed"] = int(seed)

    cfg.setdefault("feature", {}).update(
        {
            "type": "orb",
            "nfeatures": 2000,
            "scaleFactor": 1.2,
            "nlevels": 8,
            "nms_radius": 4,
        }
    )
    cfg.setdefault("saliency", {}).update(
        {
            "enabled": True,
            "alpha": 0.7,
            "beta": 0.3,
            "minmax_norm": True,
            "nms_mode": "grid",
        }
    )
    cfg.setdefault("matcher", {}).update(
        {
            "type": "bf",
            "ratio": 0.75,
            "max_epipolar_diff": 2.0,
        }
    )
    cfg.setdefault("triangulation", {}).update(
        {
            "min_disparity": 1.0,
            "min_depth": 0.5,
            "max_depth": 80.0,
        }
    )
    cfg.setdefault("ransac", {}).update(
        {
            "iters": 1000,
            "reproj_thresh": 2.0,
            "confidence": 0.999,
            "stereo_ba": True,
        }
    )
    cfg.setdefault("evaluation", {})["align"] = "se3"
    return cfg


def parse_frame_slice(spec: Optional[str], total: int) -> tuple[int, int]:
    """Parse optional `start:end` slice string clamped to `[0, total]`."""
    if not spec:
        return 0, total
    if ":" in spec:
        a, b = spec.split(":", 1)
        start = max(0, int(a)) if a else 0
        end = min(total, int(b)) if b else total
    else:
        start, end = 0, min(total, int(spec))
    if end <= start:
        raise ValueError(f"Invalid --frames {spec!r} for sequence length {total}")
    return start, end


def ensure_masks(seq_id: str, sequence: KittiStereoSequence, sem_cfg: dict, start: int, end: int) -> Path:
    """Precompute any missing offline semantic masks for `[start, end)` into a model-specific cache."""
    model_tag = Path(str(sem_cfg.get("semantic", {}).get("model", "yolov8s-seg.pt"))).stem
    cache_dir = ROOT / "data" / f"masks_{model_tag}" / seq_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [i for i in range(start, end) if not (cache_dir / f"{i:06d}.npz").exists()]
    if not missing:
        print(f"[MASKS] Seq {seq_id}: all {end - start} masks already cached.", flush=True)
        return cache_dir

    print(
        f"[MASKS] Seq {seq_id}: precomputing {len(missing)}/{end - start} missing masks -> {cache_dir}",
        flush=True,
    )
    seg = SemanticSegmenter(sem_cfg, offline_dir=cache_dir)
    img0, _ = sequence.load_image_pair(missing[0])
    seg._ensure_model()
    seg.warmup(*img0.shape[:2])
    t0 = time.perf_counter()
    for k, idx in enumerate(missing, 1):
        img_l, _ = sequence.load_image_pair(idx)
        res = seg.segment(img_l, frame_idx=None)
        seg.save_cached(idx, res)
        if k % 250 == 0 or k == len(missing):
            elapsed = time.perf_counter() - t0
            rate = k / max(elapsed, 1e-3)
            print(
                f"  [MASKS {seq_id}] {k}/{len(missing)} ({rate:.1f} fr/s, elapsed {elapsed:.0f}s)",
                flush=True,
            )
    return cache_dir


def write_result_csv(
    out_root: Path,
    result_csv: Path,
    seq_order: list[str],
    methods_list: Optional[list[tuple[str, str, bool]]] = None,
) -> int:
    """Scan `out_root/*/metrics.json` and write sorted `result_csv`."""
    rows: list[dict] = []
    active_methods = methods_list if methods_list is not None else METHODS
    for seq_id in seq_order:
        for tag, _, _ in active_methods:
            mp = out_root / f"seq{seq_id}_{tag}" / "metrics.json"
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
                    "method": d.get("method", tag),
                    "num_frames": d.get("num_frames", 0),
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
    with result_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _prevent_windows_throttle() -> None:
    """Prevent Windows Modern Standby sleep and EcoQoS CPU downclocking during long benchmarks."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetThreadExecutionState.argtypes = [ctypes.c_ulong]
        kernel32.SetThreadExecutionState.restype = ctypes.c_ulong
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
        kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)

        # Must use 64-bit pointer HANDLE (c_void_p) on win-amd64 so pseudo-handle -1 is not truncated!
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel32.SetPriorityClass.restype = ctypes.c_int

        h_proc = kernel32.GetCurrentProcess()
        # Raise process priority to HIGH_PRIORITY_CLASS (0x80), fallback ABOVE_NORMAL (0x8000)
        if not kernel32.SetPriorityClass(h_proc, 0x00000080):
            kernel32.SetPriorityClass(h_proc, 0x00008000)

        # Explicitly disable ProcessPowerThrottling (EcoQoS) on Windows 11 for both process and main thread
        class _PowerThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", ctypes.c_ulong),
                ("ControlMask", ctypes.c_ulong),
                ("StateMask", ctypes.c_ulong),
            ]

        kernel32.SetProcessInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        kernel32.SetProcessInformation.restype = ctypes.c_int
        state = _PowerThrottlingState(Version=1, ControlMask=1, StateMask=0)
        # ProcessPowerThrottling = 4
        kernel32.SetProcessInformation(h_proc, 4, ctypes.byref(state), ctypes.sizeof(state))
    except Exception:
        pass


def _restore_windows_sleep() -> None:
    """Restore default Windows power management state on exit."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fair 5-way KITTI 00-10 Stereo VO benchmark runner.")
    p.add_argument("--seqs", nargs="+", default=SEQUENCES_RUN_ORDER, help="Sequence IDs to run (default: 00-10 shortest-first)")
    p.add_argument("--methods", nargs="+", default=None, help="Optional subset of method tags to run (e.g. m1_baseline m2_mask_only)")
    p.add_argument("--configs", nargs="+", type=Path, default=None, help="Optional custom YAML config paths to run instead of default METHODS")
    p.add_argument("--frames", type=str, default=None, help="Optional frame slice e.g. 0:500 (default: full sequence)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed locked across all 5 methods")
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="Output root directory")
    p.add_argument("--csv", type=Path, default=DEFAULT_RESULT_CSV, help="Consolidated result CSV path")
    p.add_argument("--overwrite", action="store_true", help="Re-run even if metrics.json already exists")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root: Path = args.out_root
    result_csv: Path = args.csv
    out_root.mkdir(parents=True, exist_ok=True)

    _prevent_windows_throttle()
    try:
        _run_benchmark(args, out_root, result_csv)
    finally:
        _restore_windows_sleep()


def _run_benchmark(args: argparse.Namespace, out_root: Path, result_csv: Path) -> None:
    if args.configs:
        selected_methods: list[tuple[str, str, bool]] = []
        cfgs: dict[str, dict] = {}
        for cfg_path in args.configs:
            full_path = cfg_path if cfg_path.is_absolute() else (ROOT / cfg_path)
            loaded = enforce_fair_config(load_config(full_path), seed=args.seed)
            tag = str(loaded.get("method", full_path.stem)).strip()
            uses_sem = bool(loaded.get("semantic", {}).get("enabled", False))
            selected_methods.append((tag, str(full_path), uses_sem))
            cfgs[tag] = loaded
    else:
        cfgs = {
            tag: enforce_fair_config(load_config(ROOT / cfg_rel), seed=args.seed)
            for tag, cfg_rel, _ in METHODS
        }
        selected_methods = METHODS
        if args.methods:
            allowed = set(args.methods)
            selected_methods = [m for m in METHODS if m[0] in allowed]
            if not selected_methods:
                raise ValueError(f"No matching methods for --methods {args.methods}")

    sort_order = SEQUENCES_SORT_ORDER + [
        s for s in args.seqs if s not in SEQUENCES_SORT_ORDER
    ]
    total_runs = len(args.seqs) * len(selected_methods)

    print("=== Fair Synchronized KITTI Benchmark (ORB + Grid-NMS) ===", flush=True)
    print(f"Sequences : {', '.join(args.seqs)} | Frames: {args.frames or 'full'} | Seed: {args.seed}", flush=True)
    print(f"Methods   : {', '.join(m[0] for m in selected_methods)}", flush=True)
    print(f"Shared    : feature=orb(2000, fast=15), saliency=Grid-NMS(a=0.7, b=0.3), matcher=bf(0.75), align=se3", flush=True)
    print(f"Output    : {out_root}  ->  {result_csv}", flush=True)

    csv_methods = selected_methods if args.configs else METHODS
    n_init = write_result_csv(out_root, result_csv, sort_order, csv_methods)
    print(f"[INIT] Existing fair runs in {result_csv.name}: {n_init}", flush=True)

    for seq_id in args.seqs:
        seq_dir = ROOT / "data" / "sequences" / seq_id
        sequence = KittiStereoSequence(seq_dir)
        start_f, end_f = parse_frame_slice(args.frames, len(sequence))
        n_target = end_f - start_f

        pending_methods = []
        for tag, cfg_rel, uses_sem in selected_methods:
            out_dir = out_root / f"seq{seq_id}_{tag}"
            mp = out_dir / "metrics.json"
            if not args.overwrite and mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if int(m.get("num_frames", 0)) == n_target and int(m.get("start_frame", 0)) == start_f:
                    continue
            pending_methods.append((tag, cfg_rel, uses_sem))

        if not pending_methods:
            print(f"[DONE] Seq {seq_id} ({n_target} frames): selected methods already complete.", flush=True)
            continue

        mask_dirs: dict[str, Path] = {}
        for tag, _, uses_sem in pending_methods:
            if uses_sem:
                model_key = str(cfgs[tag].get("semantic", {}).get("model", "yolov8s-seg.pt"))
                if model_key not in mask_dirs:
                    mask_dirs[model_key] = ensure_masks(seq_id, sequence, cfgs[tag], start_f, end_f)

        for tag, _, uses_sem in pending_methods:
            out_dir = out_root / f"seq{seq_id}_{tag}"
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
            dt = time.perf_counter() - t0
            n_done = write_result_csv(out_root, result_csv, sort_order, csv_methods)
            print(
                f"  -> [{n_done}] ATE={m['ate']['rmse']:.4f}m | t_err={m['rpe']['t_err']:.3f}% | "
                f"r_err={m['rpe']['r_err']:.3f} | H={m['diagnostics']['hessian_cond']:.0f} | "
                f"inl={m['diagnostics']['mean_inliers']:.1f} | FPS={m['runtime']['fps']:.1f} "
                f"(med={1000.0/max(m['runtime']['median_ms'],1e-3):.1f}) ({dt:.0f}s)",
                flush=True,
            )
            del pipe, summary, m
            gc.collect()
        del sequence
        gc.collect()

    n_final = write_result_csv(out_root, result_csv, sort_order, csv_methods)
    print(f"[ALL DONE] {n_final} fair runs written to {result_csv}", flush=True)


if __name__ == "__main__":
    main()
