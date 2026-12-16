#!/usr/bin/env python3
"""Canonical CLI entry point for Instance-Aware Semantic Robust Stereo Visual Odometry.

See `docs/PROJECT_DEFINITION.md §3.2–§3.4` for CLI, YAML config schema, and output contracts.

Usage:
    python main.py --config configs/baseline.yaml --seq data/sequences/09 --out experiments/m1_09
    python main.py --config configs/motion_comp.yaml --seq data/sequences/09 --out experiments/m3_09
    python main.py --config configs/motion_comp.yaml --seq data/sequences/09 --frames 0:200 --offline-masks data/masks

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
    """Parse CLI arguments (`docs/PROJECT_DEFINITION.md §3.2`).

    Args:
        argv: Optional argv list for testing.

    Returns:
        Parsed namespace with fields: config, seq, out, frames, offline_masks, no_compensation, seed, dry_run.
    """
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Instance-Aware Semantic Robust Stereo Visual Odometry — CLI entry.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline.yaml"),
        help="YAML config selecting pipeline mode (M1 / M2-mask / M2 / M2b / M3)",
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
        help="Output directory for poses_pred.txt, metrics.json, per_frame.csv, and run.log",
    )
    p.add_argument(
        "--frames",
        type=str,
        default=None,
        help="Optional inclusive-exclusive frame slice, e.g. 0:200 or 0:1201",
    )
    p.add_argument(
        "--offline-masks",
        type=Path,
        default=None,
        help="Directory of precomputed `.npz` instance masks (e.g. data/masks)",
    )
    p.add_argument(
        "--no-compensation",
        action="store_true",
        help="Disable 6-DoF ICP motion compensation even when enabled in YAML",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed override for deterministic multi-seed runs",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate config and sequence layout; do not execute VO",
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
    "evaluation": ("align",),
}


def validate_config_schema(cfg: dict) -> list[str]:
    """Validate YAML configuration dictionary against the pipeline schema (`PROJECT_DEFINITION.md §3.3`).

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

    sem_sec = cfg.get("semantic")
    if isinstance(sem_sec, dict):
        for bool_key in ("relative_motion", "depth_cov_enabled", "coherence_enabled", "log_odds_enabled"):
            if bool_key in sem_sec and not isinstance(sem_sec[bool_key], bool):
                errors.append(f"Invalid semantic.{bool_key}={sem_sec[bool_key]!r} (expected bool)")
        if "relative_mode" in sem_sec and sem_sec["relative_mode"] is not None:
            if str(sem_sec["relative_mode"]).lower().strip() not in ("shift", "gated", "chi2", "mad"):
                errors.append(
                    f"Invalid semantic.relative_mode={sem_sec['relative_mode']!r} (expected shift|gated|chi2|mad)"
                )
        for float_key in ("tau_delta", "e_base_cap", "chi2_thresh", "min_sigma_px", "disparity_sigma_px", "depth_far_m"):
            if float_key in sem_sec and sem_sec[float_key] is not None:
                try:
                    if float(sem_sec[float_key]) < 0.0:
                        errors.append(f"Invalid semantic.{float_key}={sem_sec[float_key]!r} (expected >= 0)")
                except (TypeError, ValueError):
                    errors.append(f"Invalid semantic.{float_key}={sem_sec[float_key]!r} (expected float >= 0)")
        if "min_static_anchors" in sem_sec and sem_sec["min_static_anchors"] is not None:
            if isinstance(sem_sec["min_static_anchors"], bool) or not isinstance(sem_sec["min_static_anchors"], int) or sem_sec["min_static_anchors"] < 1:
                errors.append(f"Invalid semantic.min_static_anchors={sem_sec['min_static_anchors']!r} (expected int >= 1)")
        for int_key in ("vote_erosion", "moving_dilation"):
            if int_key in sem_sec and sem_sec[int_key] is not None:
                if isinstance(sem_sec[int_key], bool) or not isinstance(sem_sec[int_key], int) or sem_sec[int_key] < 0:
                    errors.append(f"Invalid semantic.{int_key}={sem_sec[int_key]!r} (expected int >= 0)")

    ransac_sec = cfg.get("ransac")
    if isinstance(ransac_sec, dict):
        for bool_key in ("stereo_ba", "stage1_stereo_ba"):
            if bool_key in ransac_sec and not isinstance(ransac_sec[bool_key], bool):
                errors.append(f"Invalid ransac.{bool_key}={ransac_sec[bool_key]!r} (expected bool)")
        for float_key in ("stereo_u_r_thresh_px", "stereo_u_r_weight"):
            if float_key in ransac_sec and ransac_sec[float_key] is not None:
                try:
                    if float(ransac_sec[float_key]) < 0.0:
                        errors.append(f"Invalid ransac.{float_key}={ransac_sec[float_key]!r} (expected >= 0)")
                except (TypeError, ValueError):
                    errors.append(f"Invalid ransac.{float_key}={ransac_sec[float_key]!r} (expected float >= 0)")

    mc_sec = cfg.get("motion_comp")
    if isinstance(mc_sec, dict):
        for bool_key in (
            "decouple_icp_gate",
            "prefer_core_icp",
            "refine_init_ba",
            "stereo_inv_var_icp",
            "symmetric_stereo_icp",
            "refine_obj_reproj",
            "refine_obj_stereo",
            "quality_weighted_comp",
        ):
            if bool_key in mc_sec and not isinstance(mc_sec[bool_key], bool):
                errors.append(f"Invalid motion_comp.{bool_key}={mc_sec[bool_key]!r} (expected bool)")
        for float_key in ("max_obj_translation_m", "max_obj_rotation_deg", "max_obj_tilt_deg", "comp_reproj_gate_px"):
            if float_key in mc_sec and mc_sec[float_key] is not None:
                try:
                    if float(mc_sec[float_key]) < 0.0:
                        errors.append(f"Invalid motion_comp.{float_key}={mc_sec[float_key]!r} (expected >= 0)")
                except (TypeError, ValueError):
                    errors.append(f"Invalid motion_comp.{float_key}={mc_sec[float_key]!r} (expected float >= 0)")

    return errors


def load_config(path: Path) -> dict:
    """Load YAML config, attach SHA-256 provenance digest, and run schema validation.

    Args:
        path: Path to YAML configuration file.

    Returns:
        Parsed dict with `_missing`, `_path`, `_sha256`, and `_schema_errors` metadata.
    """
    if not path.exists():
        return {"_missing": True, "_path": str(path)}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            data["_missing"] = False
            data["_path"] = str(path)
            # Short config digest logged into metrics.json for run provenance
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
    """Validate KITTI stereo sequence directory structure and calibration files (`PROJECT_DEFINITION.md §3.1`).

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
                # Verify rectified stereo projection matrices P0 and P1 are present
                if "P0:" in txt and "P1:" in txt:
                    info["calib_has_P0_P1"] = True
                else:
                    info["warnings"].append(f"calib.txt missing P0/P1 at {calib}")
            except Exception as e:
                info["warnings"].append(f"Could not read {calib}: {e}")
        else:
            info["warnings"].append(f"calib.txt not found at {calib}")

    # Stereo left/right frame count parity check
    c0 = info.get("image_0_count")
    c1 = info.get("image_1_count")
    if isinstance(c0, int) and isinstance(c1, int) and c0 != c1:
        info["errors"].append(f"image_0 count {c0} != image_1 count {c1}")

    return info


def check_imports() -> dict:
    """Verify core package modularity via smoke imports.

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

    # 2) Sequence & calibration validation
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

    # 3) Offline mask cache check
    if args.offline_masks:
        om = args.offline_masks
        if not om.exists():
            print(f"[WARN] --offline-masks path not found: {om}")
        else:
            cnt = len(list(om.glob("*.png"))) if om.is_dir() else 1
            print(f"[OK] Offline masks at {om}: {cnt} files")

    # 4) Module import verification
    imports = check_imports()
    for mod, status in imports.items():
        tag = "[OK]" if status == "ok" else "[WARN]"
        print(f"{tag} import {mod}: {status}")
    if any(v != "ok" for v in imports.values()):
        print("[WARN] One or more packages failed to import — inspect module initialization.")

    # 5) Dry-run early exit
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

    # 6) Execute End-to-End Stereo VO Pipeline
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
