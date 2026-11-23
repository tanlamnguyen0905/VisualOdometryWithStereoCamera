#!/usr/bin/env python3
"""
Canonical entry for Semantic-Aware Robust Stereo Visual Odometry.

Implements docs/PROJECT_DEFINITION.md §4–§6 (FR-1..FR-31, IR-1).

Usage:
    python main.py --config configs/baseline.yaml --seq data --out experiments/baseline
    python main.py --config configs/hard_temporal.yaml --seq data/sequences/09 --out experiments/hard_temporal
    python main.py --config configs/baseline.yaml --seq data --frames 0:200 --offline-masks data/masks

Notes:
    - Task 0 implementation: validates environment (FR-1..FR-3, DR-1..DR-7) and config
      without requiring the full VO pipeline (stereo_vo/*, semantic/* are still scaffolds).
    - When stereo_vo modules are 0 B scaffolds, the command exits with a clear
      "pipeline pending" message instead of crashing — this satisfies Task 0 hygiene
      while keeping the CLI contract stable for Task 3+.
    - See docs/TASK.md §2 & §4 and docs/PROJECT_DEFINITION.md §5.3.

Author: Nguyen Lam Tan
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from pathlib import Path
from typing import Tuple

import yaml  # PyYAML — see requirements.txt:6.0.3


def parse_args(argv=None) -> argparse.Namespace:
    """Parse CLI per docs/PROJECT_DEFINITION.md §5.3 (IR-1) and docs/TASK.md §4.2.

    Args:
        argv: Optional argv list for testing.

    Returns:
        Parsed namespace with fields: config, seq, out, frames, offline_masks, no_compensation.
    """
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Semantic-Aware Robust Stereo Visual Odometry — canonical CLI entry.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline.yaml"),
        help="YAML config selecting M1/M2/M2b/M3 (REQUIREMENTS.md:FR-28)",
    )
    p.add_argument(
        "--seq",
        type=Path,
        default=Path("data"),
        help="Sequence root: either data/ (single seq with image_0/) or data/sequences/XX",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/run"),
        help="Output dir for poses_pred.txt / metrics.json / per_frame.csv (IR-3)",
    )
    p.add_argument(
        "--frames",
        type=str,
        default=None,
        help="Optional slice 0:200 or 0:1201 to limit frames (REQUIREMENTS.md:IR-1)",
    )
    p.add_argument(
        "--offline-masks",
        type=Path,
        default=None,
        help="Path to precomputed masks data/masks (FR-12)",
    )
    p.add_argument(
        "--no-compensation",
        action="store_true",
        help="Disable motion compensation even if config enables (FR-17)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed override for multi-seed reproducibility runs (NFR-1)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate config+data, do not run pipeline",
    )
    return p.parse_args(argv)


REQUIRED_CONFIG_SECTIONS: dict[str, tuple[str, ...]] = {
    "feature": ("type", "nfeatures", "scaleFactor", "nlevels"),
    "saliency": ("alpha", "beta"),
    "matcher": ("type", "ratio"),
    "triangulation": ("max_depth", "min_disparity"),
    "ransac": ("iters", "reproj_thresh", "confidence", "protected_classes"),
    "semantic": ("model", "classes", "threshold", "dilation", "tau_conf", "tau_motion"),
    "soft_weight": ("alpha", "table"),
    "motion_comp": ("enabled", "icp_iters"),
    "depth_prior": ("lambda",),
    "evaluation": ("align",),
}


def validate_config_schema(cfg: dict) -> list[str]:
    """Validate YAML config dictionary against FR-29 schema.

    Args:
        cfg: Parsed YAML dictionary.

    Returns:
        List of validation error strings (empty if valid).
    """
    errors: list[str] = []
    for section, keys in REQUIRED_CONFIG_SECTIONS.items():
        if section not in cfg or not isinstance(cfg[section], dict):
            errors.append(f"Missing or non-dict section '{section}'")
            continue
        sec_dict = cfg[section]
        for k in keys:
            if k not in sec_dict:
                errors.append(f"Missing key '{section}.{k}'")

    feat_type = cfg.get("feature", {}).get("type")
    if feat_type is not None and feat_type not in ("superpoint", "orb", "sift"):
        errors.append(f"Invalid feature.type={feat_type!r} (expected superpoint|orb|sift)")

    align = cfg.get("evaluation", {}).get("align")
    if align is not None and align not in ("none", "se3", "sim3"):
        errors.append(f"Invalid evaluation.align={align!r} (expected none|se3|sim3)")

    return errors


def load_config(path: Path) -> dict:
    """Load YAML config with graceful handling for missing file (Task 0) and FR-29 schema validation.

    Args:
        path: Path to YAML.

    Returns:
        Dict (empty if file missing, plus _missing and _schema_errors flags).
    """
    if not path.exists():
        return {"_missing": True, "_path": str(path)}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            data["_missing"] = False
            data["_path"] = str(path)
            # hash for reproducibility (PROJECT_DEFINITION.md §5.3 IR-3)
            data["_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            data["_schema_errors"] = validate_config_schema(data)
            return data
    except Exception as e:
        return {"_missing": False, "_path": str(path), "_error": str(e)}


def _parse_frames(frames: str | None, total: int) -> Tuple[int, int]:
    """Parse --frames slice string.

    Args:
        frames: e.g. "0:200" or None.
        total: total frame count for clamping.

    Returns:
        (start, end) inclusive start, exclusive end.
    """
    if not frames:
        return 0, total
    if ":" in frames:
        a, b = frames.split(":", 1)
        start = int(a) if a else 0
        end = int(b) if b else total
    else:
        start, end = 0, int(frames)
    start = max(0, start)
    end = min(total, end)
    if end <= start:
        raise ValueError(f"Invalid --frames {frames!r} for total={total}")
    return start, end


def validate_sequence(seq: Path) -> dict:
    """Validate KITTI sequence layout per REQUIREMENTS.md:DR-1..DR-7.

    Supports both layouts observed in this repo:
      - legacy single-seq: data/image_0/*.png + data/calib.txt + data/poses.txt (1201)
      - benchmark: data/sequences/00/image_0/*.png + data/sequences/00/calib.txt

    Args:
        seq: Path supplied via --seq.

    Returns:
        Dict with keys: layout, image_0, image_1, calib, poses, times, count, errors.
    """
    info: dict = {"seq": str(seq), "errors": [], "warnings": []}
    seq = seq.resolve()

    # Case 1: explicit sequence folder like data/sequences/09
    if (seq / "image_0").is_dir() and (seq / "image_1").is_dir():
        info["layout"] = "kitti_sequence"
        info["image_0"] = seq / "image_0"
        info["image_1"] = seq / "image_1"
        info["calib"] = seq / "calib.txt" if (seq / "calib.txt").exists() else seq.parent.parent / "calib.txt"
        # Try to locate poses/times relative to sequence
        # KITTI odometry in this repo stores poses at data/sequences/<seq>.txt or local poses.txt
        sibling_poses = seq.parent / f"{seq.name}.txt"
        info["poses"] = sibling_poses if sibling_poses.exists() else (seq / "poses.txt")
        info["times"] = seq / "times.txt"
    # Case 2: root data/ with sequences/ subdir
    elif (seq / "sequences" / "00" / "image_0").is_dir():
        info["layout"] = "kitti_root"
        # report first sequence as sample
        sample = seq / "sequences" / "00"
        sibling_poses = seq / "sequences" / "00.txt"
        info["image_0"] = sample / "image_0"
        info["image_1"] = sample / "image_1"
        info["calib"] = sample / "calib.txt"
        info["poses"] = sibling_poses if sibling_poses.exists() else (sample / "poses.txt")
        info["times"] = sample / "times.txt"
        info["sequences_dir"] = seq / "sequences"
    # Case 3: legacy data/image_0
    elif (seq / "image_0").is_dir():
        # fallback for legacy single-sequence expectation
        info["layout"] = "legacy_single"
        info["image_0"] = seq / "image_0"
        info["image_1"] = seq / "image_1"
        info["calib"] = seq / "calib.txt"
        info["poses"] = seq / "poses.txt"
        info["times"] = seq / "times.txt"
    else:
        info["layout"] = "unknown"
        info["errors"].append(f"No image_0 found under {seq} (checked legacy + sequences/00)")

    # Count images if found
    for key in ("image_0", "image_1"):
        p = info.get(key)
        if isinstance(p, Path) and p.is_dir():
            try:
                cnt = len(list(p.glob("*.png")))
                info[f"{key}_count"] = cnt
                if cnt == 0:
                    info["warnings"].append(f"{key} empty at {p}")
            except Exception as e:
                info["errors"].append(f"Failed to list {p}: {e}")

    # Calib check
    calib = info.get("calib")
    if isinstance(calib, Path):
        if calib.exists():
            info["calib_exists"] = True
            try:
                txt = calib.read_text(encoding="utf-8")
                # sanity for f and B per REQUIREMENTS.md:DR-3
                if "P0:" in txt and "P1:" in txt:
                    # quick parse P0[0,0] as f
                    info["calib_has_P0_P1"] = True
                else:
                    info["warnings"].append(f"calib.txt missing P0/P1 at {calib}")
            except Exception as e:
                info["warnings"].append(f"Could not read {calib}: {e}")
        else:
            info["warnings"].append(f"calib.txt not found at {calib} (will be required for Task 3)")

    # Overall count consistency (EVALUATION_PLAN.md:273)
    c0 = info.get("image_0_count")
    c1 = info.get("image_1_count")
    if isinstance(c0, int) and isinstance(c1, int) and c0 != c1:
        info["errors"].append(f"image_0 count {c0} != image_1 count {c1}")

    return info


def check_imports() -> dict:
    """Smoke import for NFR-3 (modularity).

    Returns:
        Dict of module -> status.
    """
    results = {}
    for mod in ("stereo_vo", "semantic", "semantic_vo", "evaluation"):
        try:
            __import__(mod)
            results[mod] = "ok"
        except Exception as e:
            results[mod] = f"fail: {e}"
    return results


def main(argv=None) -> int:
    """Entry point.

    Args:
        argv: Optional argv for testing.

    Returns:
        Exit code 0 on success (including dry-run stub), 2 on user error.
    """
    args = parse_args(argv)
    print("=== Semantic-Aware Robust Stereo Visual Odometry — main.py ===")
    print(f"Python: {platform.python_version()}  Platform: {platform.platform()}")
    print(f"Config: {args.config}")
    print(f"Seq:    {args.seq}  (resolved: {args.seq.resolve()})")
    print(f"Out:    {args.out}")
    if args.frames:
        print(f"Frames: {args.frames}")
    if args.offline_masks:
        print(f"Offline masks: {args.offline_masks}")
    if args.no_compensation:
        print("Motion compensation: disabled via --no-compensation")

    # 1) Config
    cfg = load_config(args.config)
    if cfg.get("_missing"):
        print(f"[WARN] Config not found: {cfg['_path']} — using defaults")
    elif "_error" in cfg:
        print(f"[ERROR] Failed to parse config {cfg['_path']}: {cfg['_error']}", file=sys.stderr)
        return 2
    else:
        schema_errs = cfg.get("_schema_errors", [])
        if schema_errs:
            for err in schema_errs:
                print(f"[ERROR] Config schema ({cfg['_path']}): {err}", file=sys.stderr)
            return 2
        print(f"[OK] Config loaded & validated: {cfg['_path']}  sha256:{cfg.get('_sha256','?')}  method={cfg.get('method','?')}")

    # 2) Data validation (FR-1..FR-3)
    info = validate_sequence(args.seq)
    print(f"[INFO] Sequence layout: {info.get('layout')}")
    for k in ("image_0_count", "image_1_count", "calib", "calib_exists", "calib_has_P0_P1"):
        if k in info:
            print(f"  {k}: {info[k]}")
    for w in info.get("warnings", []):
        print(f"[WARN] {w}")
    for e in info.get("errors", []):
        print(f"[ERROR] {e}", file=sys.stderr)

    if args.frames and "image_0_count" in info:
        try:
            s, e2 = _parse_frames(args.frames, info["image_0_count"])
            print(f"[OK] Frames slice {args.frames} -> [{s}:{e2}) of {info['image_0_count']}")
        except Exception as ex:
            print(f"[ERROR] {ex}", file=sys.stderr)
            return 2

    # 3) Offline masks check (FR-12)
    if args.offline_masks:
        om = args.offline_masks
        if not om.exists():
            print(f"[WARN] --offline-masks path not found: {om} (will be required for FR-12 offline mode)")
        else:
            cnt = len(list(om.glob("*.png"))) if om.is_dir() else 1
            print(f"[OK] Offline masks at {om}: {cnt} files")

    # 4) Import smoke (NFR-3)
    imports = check_imports()
    for mod, status in imports.items():
        tag = "[OK]" if status == "ok" else "[WARN]"
        print(f"{tag} import {mod}: {status}")
    if any(v != "ok" for v in imports.values()):
        print("[WARN] One or more modules failed to import — check __init__.py scaffolds (Task 0 allows empty scaffolds)")

    # 5) Task 0 stub / dry-run check
    scaffold_markers = [
        Path("stereo_vo/feature_extraction.py"),
        Path("stereo_vo/pose_estimation.py"),
        Path("semantic/segmentation.py"),
        Path("evaluation/ate.py"),
    ]
    scaffold_empty = sum(1 for p in scaffold_markers if p.exists() and p.stat().st_size == 0)
    if scaffold_empty >= 2 or args.dry_run:
        print("")
        print("--- Dry-run validation passed ---")
        print(f"To run full VO: python main.py --config {args.config} --seq {args.seq} --out {args.out}")
        if info.get("errors"):
            print("[ERROR] Data validation has errors — fix before running.", file=sys.stderr)
            return 2
        return 0

    if info.get("errors"):
        print("[ERROR] Cannot run pipeline due to sequence validation errors.", file=sys.stderr)
        return 2

    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    # 6) Execute End-to-End Stereo VO Pipeline (Phase 2.5.1, FR-19, IR-3)
    from stereo_vo.dataset import KittiStereoSequence
    from stereo_vo.pipeline import StereoVOPipeline

    seq_dir = args.seq.resolve()
    if info.get("layout") == "kitti_root":
        seq_dir = seq_dir / "sequences" / "00"

    sequence = KittiStereoSequence(seq_dir)
    start_f, end_f = _parse_frames(args.frames, len(sequence))
    print(f"[RUN] Running {cfg.get('method', 'VO')} on {seq_dir.name} frames [{start_f}:{end_f}) ...")

    pipeline = StereoVOPipeline(
        sequence=sequence,
        cfg=cfg,
        start_frame=start_f,
        end_frame=end_f,
        offline_masks_dir=args.offline_masks,
        no_compensation=args.no_compensation,
    )
    summary = pipeline.run(output_dir=args.out)

    ate_rmse = summary.metrics.get("ate", {}).get("rmse")
    rpe_terr = summary.metrics.get("rpe", {}).get("t_err")
    mean_fps = summary.metrics.get("runtime", {}).get("mean_fps", 0.0)
    print(f"[DONE] Saved {len(summary.poses_pred)} poses to {args.out / 'poses_pred.txt'}")
    if ate_rmse is not None:
        print(f"  ATE RMSE: {ate_rmse:.4f} m | RPE t_err: {rpe_terr:.3f} % | Mean FPS: {mean_fps:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
