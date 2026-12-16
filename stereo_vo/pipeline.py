"""End-to-End Stereo Visual Odometry Baseline Pipeline Engine (Generator + Batch).

Implements:
- Generator-based frame-by-frame streaming (`StereoVOPipeline.step()`) for interactive
  Streamlit real-time visualization (`app.py`).
- Batch execution (`StereoVOPipeline.run()`) for CLI (`main.py`), exporting:
  `poses_pred.txt`, `metrics.json`, `per_frame.csv`, and `config.yaml`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import queue
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import cv2
import numpy as np
import yaml

from evaluation.ate import compute_ate
from evaluation.diagnostics import summarize_diagnostics
from evaluation.rpe import compute_rpe
from stereo_vo.dataset import KittiStereoSequence, save_kitti_poses
from stereo_vo.feature_extraction import extract
from stereo_vo.pose_estimation import estimate as estimate_pose
from stereo_vo.stereo_matching import match_stereo
from stereo_vo.temporal_matching import match_temporal
from stereo_vo.triangulation import triangulate_stereo

# Keypoint visualization status codes for camera overlays and telemetry
KP_STATIC_INLIER = 0
KP_PARKED_CAR_RETAINED = 1
KP_DYNAMIC_REJECTED = 2
KP_MOTION_COMPENSATED = 3
KP_GEOMETRIC_OUTLIER = 4

logger = logging.getLogger(__name__)

_TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "opencv-python",
    "PyYAML",
    "torch",
    "torchvision",
    "ultralytics",
    "open3d",
)


def _seed_everything(seed: int) -> None:
    """Fix deterministic RNG seeds across Python, NumPy, OpenCV, and PyTorch.

    Args:
        seed: Non-negative integer random seed.
    """
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    if hasattr(cv2, "setRNGSeed"):
        cv2.setRNGSeed(seed_int)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.manual_seed(seed_int)
            if torch_mod.cuda.is_available():
                torch_mod.cuda.manual_seed_all(seed_int)
        except Exception as exc:
            logger.warning("_seed_everything: failed to seed torch RNG (seed=%d): %s", seed_int, exc)


def _get_git_commit() -> str:
    """Return short Git HEAD commit hash, or `'unknown'` outside a Git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8").strip() or "unknown"
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("_get_git_commit: unable to resolve git HEAD: %s", exc)
        return "unknown"


def _collect_reproducibility_metadata(
    cfg: Mapping[str, Any],
    align_mode: str,
) -> dict[str, Any]:
    """Collect reproducibility metadata for `metrics.json` and `run.log`.

    Args:
        cfg: Resolved pipeline configuration mapping.
        align_mode: ATE alignment mode (`'none'`, `'se3'`, or `'sim3'`).

    Returns:
        Dictionary containing `git_commit`, `config_sha256`, `seed`, `aligned_with_scale`,
        `timestamp_utc`, `hardware`, and `package_versions`.
    """
    clean_cfg = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    cfg_sha = cfg.get("_sha256")
    if not cfg_sha:
        dumped = yaml.safe_dump(clean_cfg, sort_keys=True).encode("utf-8")
        cfg_sha = hashlib.sha256(dumped).hexdigest()[:12]

    cuda_available = False
    gpu_name: Optional[str] = None
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch_mod.cuda.get_device_name(0))
        except Exception as exc:
            logger.warning("_collect_reproducibility_metadata: failed to query CUDA device: %s", exc)

    pkg_versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue

    return {
        "git_commit": _get_git_commit(),
        "config_sha256": str(cfg_sha),
        "seed": int(cfg.get("seed", 42)),
        "aligned_with_scale": bool(align_mode.lower().strip() == "sim3"),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(),
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
        },
        "package_versions": pkg_versions,
    }


def _format_run_log(metrics: Mapping[str, Any], seq_name: str, output_dir: Path) -> str:
    """Format a human-readable `run.log` summary."""
    ate = metrics.get("ate", {})
    rpe = metrics.get("rpe", {})
    diag = metrics.get("diagnostics", {})
    rt = metrics.get("runtime", {})
    hw = metrics.get("hardware", {})
    pkgs = metrics.get("package_versions", {})

    lines = [
        "=== Semantic-Aware Robust Stereo Visual Odometry — Run Log ===",
        f"Timestamp (UTC): {metrics.get('timestamp_utc', 'unknown')}",
        f"Method:          {metrics.get('method', 'unknown')}",
        f"Sequence:        {seq_name}  frames=[{metrics.get('start_frame', 0)}:{metrics.get('end_frame', 0)}) ({metrics.get('num_frames', 0)} frames)",
        f"Output Dir:      {output_dir}",
        f"Git Commit:      {metrics.get('git_commit', 'unknown')}",
        f"Config SHA256:   {metrics.get('config_sha256', 'unknown')}",
        f"Seed:            {metrics.get('seed', 42)}",
        f"Scale Aligned:   {metrics.get('aligned_with_scale', False)}",
        f"Hardware:        {hw.get('platform', '?')} | Python {hw.get('python', '?')} | CUDA={hw.get('cuda_available', False)} ({hw.get('gpu_name') or 'CPU'})",
        "Packages:        " + ", ".join(f"{k}=={v}" for k, v in pkgs.items()),
        "",
        "--- Evaluation Summary ---",
    ]
    if ate:
        lines.append(
            f"ATE [m]:         rmse={ate.get('rmse', 0.0):.4f}  mean={ate.get('mean', 0.0):.4f}  "
            f"median={ate.get('median', 0.0):.4f}  max={ate.get('max', 0.0):.4f}"
        )
    if rpe:
        lines.append(
            f"RPE:             t_err={rpe.get('t_err', 0.0):.3f}%  r_err={rpe.get('r_err', 0.0):.3f} deg/100m  "
            f"trans_rmse={rpe.get('trans_rmse', 0.0):.4f} m  rot_rmse={rpe.get('rot_rmse', 0.0):.4f} deg"
        )
    if diag:
        lines.append(
            f"Diagnostics:     inliers={diag.get('mean_inliers', 0.0):.2f}  hessian_cond={diag.get('hessian_cond', 0.0):.1f}  "
            f"scale_drift={diag.get('scale_drift', 0.0):.5f}  mask_ratio={diag.get('mask_ratio', 0.0):.5f}  "
            f"moving_ratio={diag.get('moving_ratio', 0.0):.5f}  parked_kept={diag.get('parked_kept', 0.0):.5f}  "
            f"skip_ratio={diag.get('skip_ratio', 0.0):.4f}  failure_rate={diag.get('failure_rate', 0.0):.4f}"
        )
    lines.append(
        f"Runtime [ms]:    mean={rt.get('mean_ms', 0.0):.2f}  median={rt.get('median_ms', 0.0):.2f}  "
        f"p95={rt.get('p95_ms', 0.0):.2f}  std={rt.get('std_ms', 0.0):.2f}  fps={rt.get('fps', 0.0):.2f}"
    )
    bd = rt.get("breakdown", {})
    if bd:
        lines.append(
            "Breakdown [ms]:  " + "  ".join(f"{k}={v:.2f}" for k, v in bd.items())
        )
    return "\n".join(lines) + "\n"


@dataclass
class FrameResult:
    """Per-frame output yielded by `StereoVOPipeline.step()` for live UI and telemetry."""

    frame_idx: int
    timestamp: float
    pose_pred: np.ndarray
    pose_gt: Optional[np.ndarray]
    image_left: np.ndarray
    kps_left: np.ndarray
    pts_2d_matched: np.ndarray
    pts_2d_prev_matched: np.ndarray
    inlier_mask: np.ndarray
    kp_status: np.ndarray
    num_features: int = 0
    num_stereo: int = 0
    num_temporal: int = 0
    num_inliers: int = 0
    hessian_cond: float = 1.0
    hessian_rank: int = 6
    mean_reproj_error: float = 0.0
    ate_rmse_so_far: float = 0.0
    rpe_step_m: float = 0.0
    runtime_ms: dict[str, float] = field(default_factory=dict)
    # Instance-aware semantic perception outputs (None / 0 / False when semantic.enabled is False)
    semantic_labels: Optional[np.ndarray] = None
    instance_ids: Optional[np.ndarray] = None
    dynamic_mask: Optional[np.ndarray] = None
    moving_mask: Optional[np.ndarray] = None
    parked_mask: Optional[np.ndarray] = None
    p_dyn: Optional[np.ndarray] = None
    mask_ratio: float = 0.0
    moving_ratio: float = 0.0
    parked_kept: float = 0.0
    num_dynamic_rejected: int = 0
    num_parked_retained: int = 0
    num_compensated: int = 0
    w_mean: float = 1.0
    semantic_skipped: bool = False
    protected_init_used: bool = False
    e_base_px: float = 0.0


@dataclass
class PipelineRunSummary:
    """Complete trajectory, per-frame telemetry, and evaluation summary from `StereoVOPipeline.run()`."""

    poses_pred: np.ndarray
    poses_gt: Optional[np.ndarray]
    per_frame_records: list[dict[str, Any]]
    metrics: dict[str, Any]


class StereoVOPipeline:
    """End-to-end Stereo Visual Odometry pipeline with optional instance-aware semantic perception.

    Args:
        sequence: Loaded `KittiStereoSequence` instance.
        cfg: Parsed YAML configuration dictionary (`configs/*.yaml`).
        start_frame: Inclusive starting frame index (`default = 0`).
        end_frame: Exclusive ending frame index (`default = len(sequence)`).
        offline_masks_dir: Optional root or per-sequence directory for precomputed `.npz` masks.
        no_compensation: Force-disable 6-DoF ICP motion compensation even if enabled in YAML.
        segmenter: Optional pre-built `SemanticSegmenter` instance (reused across runs / injected in tests).
    """

    def __init__(
        self,
        sequence: KittiStereoSequence,
        cfg: Mapping[str, Any],
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        offline_masks_dir: Optional[Path] = None,
        no_compensation: bool = False,
        segmenter: Optional[Any] = None,
    ) -> None:
        self.sequence = sequence
        self.cfg = dict(cfg)
        self.start_frame = max(0, int(start_frame))
        total = len(sequence)
        self.end_frame = min(total, int(end_frame)) if end_frame is not None else total
        if self.end_frame <= self.start_frame:
            raise ValueError(
                f"Invalid frame range [{self.start_frame}, {self.end_frame}) for sequence of length {total}"
            )
        self.offline_masks_dir = Path(offline_masks_dir) if offline_masks_dir is not None else None
        self.no_compensation = bool(no_compensation)
        self._segmenter = segmenter
        sem_cfg = self.cfg.get("semantic", {}) if isinstance(self.cfg, Mapping) else {}
        self.semantic_enabled = bool(sem_cfg.get("enabled", False)) if isinstance(sem_cfg, Mapping) else False

    def _resolve_offline_cache_dir(self) -> Optional[Path]:
        """Resolve per-sequence offline mask cache directory (`data/masks/<seq>`)."""
        if self.offline_masks_dir is None:
            return None
        seq_dir = getattr(self.sequence, "seq_dir", None)
        if seq_dir is not None:
            candidate = self.offline_masks_dir / Path(seq_dir).name
            if candidate.is_dir():
                return candidate
        return self.offline_masks_dir

    def step(self, live_ate_interval: int = 1) -> Iterator[FrameResult]:
        """Execute Stereo VO frame-by-frame, yielding `FrameResult` at each step.

        Args:
            live_ate_interval: Recompute `ate_rmse_so_far` every N frames (`0` disables per-frame
                live ATE, `1` computes every frame for live UI).

        Yields:
            `FrameResult` containing current pose, matched keypoints, status labels,
            and runtime breakdown.
        """
        calib = self.sequence.calib
        K = calib.K
        _seed_everything(int(self.cfg.get("seed", 42)))

        # Normalize ground-truth trajectory relative to start_frame so T_0 = I
        gt_origin_inv: Optional[np.ndarray] = None
        if self.sequence.poses_gt is not None:
            gt_origin_inv = np.linalg.inv(self.sequence.poses_gt[self.start_frame])

        T_global = np.eye(4, dtype=np.float64)
        pred_history: list[np.ndarray] = []
        gt_history: list[np.ndarray] = []

        # Lazy semantic module setup (clean no-op when semantic.enabled is False)
        seg_engine: Optional[Any] = None
        build_mask_from_result_fn: Optional[Any] = None
        compute_mask_ratio_fn: Optional[Any] = None
        sample_at_fn: Optional[Any] = None
        compute_reproj_res_fn: Optional[Any] = None
        compute_reproj_vecs_fn: Optional[Any] = None
        compute_ray_sens_fn: Optional[Any] = None
        compute_chi2_fn: Optional[Any] = None
        filter_dynamic_fn: Optional[Any] = None
        filter_dynamic_stateful_fn: Optional[Any] = None
        build_motion_masks_fn: Optional[Any] = None
        compute_keep_mask_fn: Optional[Any] = None
        compute_soft_weights_fn: Optional[Any] = None
        compensate_rigid_objects_fn: Optional[Any] = None
        ignore_label_val = 255
        saliency_enabled = bool(self.cfg.get("saliency", {}).get("enabled", False))
        stereo_ba_enabled = bool(self.cfg.get("ransac", {}).get("stereo_ba", False))
        stage1_stereo_ba = bool(self.cfg.get("ransac", {}).get("stage1_stereo_ba", False)) and stereo_ba_enabled
        motion_aware_p_dyn = bool(self.cfg.get("saliency", {}).get("motion_aware_p_dyn", False))
        motion_aware_dilate_px = int(self.cfg.get("saliency", {}).get("motion_aware_dilate_px", 12))
        sem_subcfg = self.cfg.get("semantic", {}) if isinstance(self.cfg.get("semantic"), Mapping) else {}
        sem_mode = str(sem_subcfg.get("mode", "none")).lower().strip()
        rel_motion_enabled = bool(sem_subcfg.get("relative_motion", False))
        rel_motion_mode = str(sem_subcfg.get("relative_mode", "shift")).lower().strip()
        e_base_cap = float(sem_subcfg.get("e_base_cap", 2.0))
        min_static_anchors = int(sem_subcfg.get("min_static_anchors", 10))
        gated_e0 = float(sem_subcfg.get("e0", 0.90))
        gated_rho_lo = float(sem_subcfg.get("rho_lo", 0.30))
        gated_rho_hi = float(sem_subcfg.get("rho_hi", 0.55))
        gated_err_lo = float(sem_subcfg.get("err_lo", 1.50))
        gated_err_hi = float(sem_subcfg.get("err_hi", 2.50))
        gated_shift_min = float(sem_subcfg.get("shift_min", -0.50))
        gated_shift_max = float(sem_subcfg.get("shift_max", 0.70))
        stat_min_sigma_px = float(sem_subcfg.get("min_sigma_px", 0.35))
        depth_cov_enabled = bool(sem_subcfg.get("depth_cov_enabled", False))
        disp_sigma_px = float(sem_subcfg.get("disparity_sigma_px", 0.70))
        depth_far_m = float(sem_subcfg.get("depth_far_m", 20.0))
        depth_far_alpha = float(sem_subcfg.get("depth_far_alpha", 0.35))
        fallback_sigma_px = float(sem_subcfg.get("fallback_sigma_px", 1.25))
        moving_dilation = max(0, int(sem_subcfg.get("moving_dilation", 0) or 0))
        coherence_enabled = bool(sem_subcfg.get("coherence_enabled", False))
        log_odds_enabled = bool(sem_subcfg.get("log_odds_enabled", False))
        lo_decay_cfg = float(sem_subcfg.get("log_odds_decay", 0.90))
        mc_subcfg = self.cfg.get("motion_comp", {}) if isinstance(self.cfg.get("motion_comp"), Mapping) else {}
        decouple_icp_gate = bool(mc_subcfg.get("decouple_icp_gate", False))
        refine_init_ba = bool(mc_subcfg.get("refine_init_ba", False))
        refine_obj_stereo = bool(mc_subcfg.get("refine_obj_stereo", False))
        drop_uncomp_moving = bool(mc_subcfg.get("drop_uncompensated_moving", False))
        use_stateful_filter = coherence_enabled or log_odds_enabled or decouple_icp_gate
        soft_weight_enabled = bool(self.cfg.get("soft_weight", {}).get("enabled", False))
        motion_comp_enabled = (not self.no_compensation) and bool(
            self.cfg.get("motion_comp", {}).get("enabled", False)
        )

        if self.semantic_enabled:
            from semantic.dynamic_mask import (
                build_mask_from_result,
                dilate_mask,
                mask_ratio as _mask_ratio,
                sample_at,
            )
            from semantic.segmentation import IGNORE_LABEL, SemanticSegmenter
            from semantic.temporal_filter import (
                build_motion_masks,
                compute_chi2_scores,
                compute_reprojection_residual_vectors,
                compute_reprojection_residuals,
                compute_stereo_ray_sensitivity,
                filter_dynamic,
                filter_dynamic_stateful,
            )
            from semantic_vo.hard_filter import compute_keep_mask
            from semantic_vo.motion_compensation import compensate_rigid_objects
            from semantic_vo.soft_weighting import weights as compute_soft_weights

            build_mask_from_result_fn = build_mask_from_result
            compute_mask_ratio_fn = _mask_ratio
            dilate_mask_fn = dilate_mask
            sample_at_fn = sample_at
            compute_reproj_res_fn = compute_reprojection_residuals
            compute_reproj_vecs_fn = compute_reprojection_residual_vectors
            compute_ray_sens_fn = compute_stereo_ray_sensitivity
            compute_chi2_fn = compute_chi2_scores
            filter_dynamic_fn = filter_dynamic
            filter_dynamic_stateful_fn = filter_dynamic_stateful
            build_motion_masks_fn = build_motion_masks
            compute_keep_mask_fn = compute_keep_mask
            compute_soft_weights_fn = compute_soft_weights
            compensate_rigid_objects_fn = compensate_rigid_objects
            ignore_label_val = IGNORE_LABEL

            if self._segmenter is not None:
                seg_engine = self._segmenter
            else:
                cache_dir = self._resolve_offline_cache_dir()
                seg_engine = SemanticSegmenter(self.cfg, offline_dir=cache_dir)
                self._segmenter = seg_engine

        # State from frames t-1 and t-2 (for 3-frame temporal consistency check)
        pts3d_prev = np.empty((0, 3), dtype=np.float64)
        pts2d_prev = np.empty((0, 2), dtype=np.float64)
        desc_prev: Optional[np.ndarray] = None
        p_dyn_prev: Optional[np.ndarray] = None
        m_moving_prev: Optional[np.ndarray] = None
        T_prev_rel = np.eye(4, dtype=np.float64)
        T_global_prev2: Optional[np.ndarray] = None
        landmark_t2_pts3d = np.empty((0, 3), dtype=np.float64)
        landmark_t2_valid = np.empty((0,), dtype=bool)
        landmark_log_odds_prev = np.empty((0,), dtype=np.float64)

        last_ate_rmse = 0.0
        feat_pool = ThreadPoolExecutor(max_workers=2)

        # Async background I/O prefetch (PNG decoding + offline .npz cache decompression)
        prefetch_q: queue.Queue[Any] = queue.Queue(maxsize=4)
        stop_evt = threading.Event()
        can_prefetch_cache = (
            self.semantic_enabled
            and seg_engine is not None
            and hasattr(seg_engine, "load_cached")
            and getattr(seg_engine, "offline_dir", None) is not None
        )

        def _prefetch_worker() -> None:
            try:
                for p_idx in range(self.start_frame, self.end_frame):
                    if stop_evt.is_set():
                        return
                    fp = self.sequence[p_idx]
                    cached_res = seg_engine.load_cached(p_idx) if can_prefetch_cache else None
                    while not stop_evt.is_set():
                        try:
                            prefetch_q.put((p_idx, fp, cached_res), timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                prefetch_q.put(("__ERR__", exc, None))
            finally:
                while not stop_evt.is_set():
                    try:
                        prefetch_q.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        continue

        prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True)
        prefetch_thread.start()

        try:
          while True:
            item = prefetch_q.get()
            if item is None:
                break
            if item[0] == "__ERR__":
                raise item[1]
            idx, frame_pair, prefetched_seg = item
            t_frame_start = time.perf_counter()
            img_l = frame_pair.image_left
            img_r = frame_pair.image_right

            # Kick off right-image feature extraction immediately so CPU overlaps with GPU YOLO.
            # Keep grid-stratified sampling (P_dyn=None) on img_r so right keypoints cover the same
            # spatial cells as left saliency-sampled keypoints for high stereo match recall.
            t_feat_r_start = time.perf_counter()
            fut_r = feat_pool.submit(extract, img_r, self.cfg, None)

            pose_gt_rel: Optional[np.ndarray] = None
            if frame_pair.pose_gt is not None and gt_origin_inv is not None:
                pose_gt_rel = gt_origin_inv @ frame_pair.pose_gt

            # 0) Semantic Segmentation & Dynamic Mask
            t_seg = 0.0
            sem_labels_map: Optional[np.ndarray] = None
            inst_ids_curr: Optional[np.ndarray] = None
            dyn_mask_curr: Optional[np.ndarray] = None
            conf_curr: Optional[np.ndarray] = None
            p_dyn_curr: Optional[np.ndarray] = None
            m_ratio = 0.0
            moving_ratio = 0.0
            parked_kept = 0.0
            num_dynamic_rejected = 0
            num_parked_retained = 0
            num_compensated = 0
            w_mean = 1.0
            sem_skipped = False
            e_base_px = 0.0

            if self.semantic_enabled and seg_engine is not None and build_mask_from_result_fn is not None:
                t0 = time.perf_counter()
                if prefetched_seg is not None:
                    seg_res = prefetched_seg
                else:
                    seg_res = seg_engine.segment(img_l, frame_idx=idx)
                t_seg = (time.perf_counter() - t0) * 1000.0
                dyn_mask_curr, conf_curr, p_dyn_curr = build_mask_from_result_fn(seg_res, self.cfg)
                m_ratio = float(compute_mask_ratio_fn(dyn_mask_curr))
                sem_skipped = bool(seg_res.skipped)
                sem_labels_map = None if sem_skipped else seg_res.labels
                inst_ids_curr = None if sem_skipped else seg_res.instance_ids

            # 1) Feature Extraction — img_r was launched before seg; now run img_l concurrently
            t0 = time.perf_counter()
            if saliency_enabled and not sem_skipped and p_dyn_curr is not None:
                if motion_aware_p_dyn:
                    if m_moving_prev is not None and np.any(m_moving_prev):
                        mov_gate = dilate_mask_fn(
                            m_moving_prev.astype(np.uint8), motion_aware_dilate_px
                        ).astype(bool)
                        p_dyn_for_saliency = np.where(mov_gate, p_dyn_curr, 0.0)
                    else:
                        p_dyn_for_saliency = None
                else:
                    p_dyn_for_saliency = p_dyn_curr
            else:
                p_dyn_for_saliency = None
            fut_l = feat_pool.submit(extract, img_l, self.cfg, p_dyn_for_saliency)
            kpts_l, desc_l, _ = fut_l.result()
            kpts_r, desc_r, _ = fut_r.result()
            t_feat = (time.perf_counter() - t0) * 1000.0

            # 2) Stereo Matching & Triangulation for current frame 
            t0 = time.perf_counter()
            stereo_m = match_stereo(
                kpts_l=kpts_l,
                desc_l=desc_l,
                kpts_r=kpts_r,
                desc_r=desc_r,
                cfg=self.cfg,
                P_dyn_l=None,
            )
            t_match_stereo = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            tri_curr = triangulate_stereo(
                pts_l=stereo_m["pts_l"],
                disparities=stereo_m["disparities"],
                calib=calib,
                cfg=self.cfg,
            )
            valid_stereo_idx_l = stereo_m["idx_l"][tri_curr["valid_indices"]]
            pts3d_curr = tri_curr["pts_3d"]
            pts2d_curr_stereo = tri_curr["pts_2d_l"]
            u_r_curr_stereo = (
                pts2d_curr_stereo[:, 0] - stereo_m["disparities"][tri_curr["valid_indices"]]
                if len(pts2d_curr_stereo) > 0
                else np.empty((0,), dtype=np.float64)
            )
            desc_curr_stereo = (
                desc_l[valid_stereo_idx_l] if len(valid_stereo_idx_l) > 0 else np.empty((0, 32), dtype=np.uint8)
            )
            t_tri = (time.perf_counter() - t0) * 1000.0

            # First frame in slice initializes reference landmarks
            if idx == self.start_frame:
                pts3d_prev = pts3d_curr
                pts2d_prev = pts2d_curr_stereo
                desc_prev = desc_curr_stereo
                p_dyn_prev = p_dyn_curr if not sem_skipped else None
                m_moving_prev = None
                landmark_t2_pts3d = np.zeros((len(pts3d_curr), 3), dtype=np.float64)
                landmark_t2_valid = np.zeros(len(pts3d_curr), dtype=bool)
                landmark_log_odds_prev = np.zeros((len(pts3d_curr),), dtype=np.float64)
                T_global_prev2 = None

                pred_history.append(T_global.copy())
                if pose_gt_rel is not None:
                    gt_history.append(pose_gt_rel.copy())

                M_moving_init: Optional[np.ndarray] = None
                M_parked_init: Optional[np.ndarray] = None
                if dyn_mask_curr is not None and not sem_skipped:
                    if sem_mode in ("hard_temporal", "soft_weight", "motion_comp"):
                        M_moving_init = np.zeros_like(dyn_mask_curr, dtype=bool)
                        M_parked_init = np.asarray(dyn_mask_curr, dtype=bool)
                    else:
                        M_moving_init = np.asarray(dyn_mask_curr, dtype=bool)
                        M_parked_init = np.zeros_like(dyn_mask_curr, dtype=bool)

                t_total = (time.perf_counter() - t_frame_start) * 1000.0
                fps = 1000.0 / max(t_total, 1e-3)
                yield FrameResult(
                    frame_idx=idx,
                    timestamp=frame_pair.timestamp,
                    pose_pred=T_global.copy(),
                    pose_gt=pose_gt_rel.copy() if pose_gt_rel is not None else None,
                    image_left=img_l,
                    kps_left=kpts_l,
                    pts_2d_matched=pts2d_curr_stereo,
                    pts_2d_prev_matched=pts2d_curr_stereo,
                    inlier_mask=np.ones(len(pts2d_curr_stereo), dtype=bool),
                    kp_status=np.full(len(pts2d_curr_stereo), KP_STATIC_INLIER, dtype=np.int32),
                    num_features=len(kpts_l),
                    num_stereo=len(pts3d_curr),
                    num_temporal=len(pts3d_curr),
                    num_inliers=len(pts3d_curr),
                    hessian_cond=1.0,
                    hessian_rank=6,
                    mean_reproj_error=0.0,
                    ate_rmse_so_far=0.0,
                    rpe_step_m=0.0,
                    runtime_ms={
                        "t_feat": t_feat,
                        "t_seg": t_seg,
                        "t_match": t_match_stereo,
                        "t_tri": t_tri,
                        "t_pose": 0.0,
                        "t_ba": 0.0,
                        "t_total": t_total,
                        "fps": fps,
                    },
                    semantic_labels=sem_labels_map,
                    instance_ids=inst_ids_curr,
                    dynamic_mask=dyn_mask_curr,
                    moving_mask=M_moving_init,
                    parked_mask=M_parked_init,
                    p_dyn=p_dyn_curr,
                    mask_ratio=m_ratio,
                    moving_ratio=0.0,
                    parked_kept=m_ratio if sem_mode in ("hard_temporal", "soft_weight", "motion_comp") else 0.0,
                    num_dynamic_rejected=0,
                    num_parked_retained=0,
                    num_compensated=0,
                    w_mean=1.0,
                    semantic_skipped=sem_skipped,
                    protected_init_used=False,
                    e_base_px=0.0,
                )
                continue

            # 3) Temporal Matching between t-1 3D landmarks and frame t 2D keypoints
            # In M2-mask / M2 / M2b / M3 modes, defer dynamic handling to temporal_filter,
            # hard_filter, soft_weighting, or motion_compensation.
            use_semantic_stage = (
                self.semantic_enabled
                and not sem_skipped
                and dyn_mask_curr is not None
                and sem_mode in ("mask_only", "hard_temporal", "soft_weight", "motion_comp")
            )
            t0 = time.perf_counter()
            temp_m = match_temporal(
                pts3d_prev=pts3d_prev,
                kpts_prev=pts2d_prev,
                desc_prev=desc_prev if desc_prev is not None else np.empty((0, 32), dtype=np.uint8),
                kpts_curr=kpts_l,
                desc_curr=desc_l,
                cfg=self.cfg,
                P_dyn_prev=None if use_semantic_stage else p_dyn_prev,
                P_dyn_curr=None if (use_semantic_stage or sem_skipped) else p_dyn_curr,
            )
            t_match_temp = (time.perf_counter() - t0) * 1000.0
            t_match = t_match_stereo + t_match_temp

            m_idx_prev = temp_m["idx_prev"]
            m_idx_curr = temp_m["idx_curr"]
            m_pts3d = temp_m["pts_3d"]
            m_pts2d_prev = temp_m["pts_2d_prev"]
            m_pts2d_curr = temp_m["pts_2d_curr"]
            n_temp = len(m_pts3d)

            kp_status = np.full(n_temp, KP_STATIC_INLIER, dtype=np.int32)

            # Sample Cityscapes labels at matched keypoints for Protected RANSAC Init
            sem_labels_matched: Optional[np.ndarray] = None
            if sem_labels_map is not None and sample_at_fn is not None and n_temp > 0:
                sem_labels_matched = sample_at_fn(sem_labels_map, m_pts2d_curr, fill_value=ignore_label_val)

            # 3.5) Selective Temporal Consistency Check, Hard Filter,
            #      Soft-Weighting & ICP Motion Compensation
            keep_mask = np.ones(n_temp, dtype=bool)
            on_dyn_kpts = np.zeros(n_temp, dtype=bool)
            is_moving_kpts = np.zeros(n_temp, dtype=bool)
            t_stage1_pose_ms = 0.0
            icp_eligible_kpts: Optional[np.ndarray] = None
            core_mask_kpts: Optional[np.ndarray] = None
            inst_log_odds_curr: dict[int, float] = {}
            prior_lo_matched: Optional[np.ndarray] = None
            if log_odds_enabled and n_temp > 0 and len(landmark_log_odds_prev) == len(pts3d_prev):
                prior_lo_matched = landmark_log_odds_prev[m_idx_prev]
            comp_mask = np.zeros(n_temp, dtype=bool)
            comp_indices_arr: Optional[np.ndarray] = None
            soft_weights_kpts: Optional[np.ndarray] = None
            comp_pts3d: Optional[np.ndarray] = None
            comp_pts2d: Optional[np.ndarray] = None
            comp_weights: Optional[np.ndarray] = None
            M_moving_curr: Optional[np.ndarray] = None
            M_parked_curr: Optional[np.ndarray] = None
            m_u_right: Optional[np.ndarray] = None
            if (stereo_ba_enabled or refine_obj_stereo) and n_temp > 0:
                kp_to_s_ur = {int(kp_id): pos for pos, kp_id in enumerate(valid_stereo_idx_l)}
                m_u_right = np.full(n_temp, np.nan, dtype=np.float64)
                for k_m in range(n_temp):
                    s_pos = kp_to_s_ur.get(int(m_idx_curr[k_m]))
                    if s_pos is not None:
                        m_u_right[k_m] = u_r_curr_stereo[s_pos]

            if (
                use_semantic_stage
                and n_temp > 0
                and dyn_mask_curr is not None
                and sample_at_fn is not None
                and compute_keep_mask_fn is not None
            ):
                on_dyn_kpts = sample_at_fn(dyn_mask_curr, m_pts2d_curr, fill_value=False).astype(bool)

                if sem_mode == "mask_only":
                    # M2-mask (DS-SLAM / DynaSLAM blind deletion): drop all M == 1
                    keep_mask = compute_keep_mask_fn(
                        m_pts2d_curr, dyn_mask_curr, None, self.cfg, apply_dilation=False
                    )
                    M_moving_curr = np.asarray(dyn_mask_curr, dtype=bool)
                    M_parked_curr = np.zeros_like(M_moving_curr, dtype=bool)
                    moving_ratio = m_ratio
                    parked_kept = 0.0
                elif (
                    sem_mode in ("hard_temporal", "soft_weight", "motion_comp")
                    and compute_reproj_res_fn is not None
                    and filter_dynamic_fn is not None
                    and build_motion_masks_fn is not None
                ):
                    # M2 / M2b / M3: estimate static-anchor pose first, then check 3-frame reprojection
                    # residuals (t-2..t) so parked cars are separated from moving vehicles.
                    static_cand = ~on_dyn_kpts
                    static_inlier_mask = np.zeros(n_temp, dtype=bool)
                    T_rel_init = T_prev_rel.copy()
                    if int(np.sum(static_cand)) >= 6:
                        t_s1 = time.perf_counter()
                        static_lbls = sem_labels_matched[static_cand] if sem_labels_matched is not None else None
                        _, _, inl_static_sub, init_det = estimate_pose(
                            pts3d=m_pts3d[static_cand],
                            pts2d=m_pts2d_curr[static_cand],
                            K=K,
                            W=None,
                            cfg=self.cfg,
                            semantic_labels=static_lbls,
                            return_details=True,
                            refine_ba=refine_init_ba,
                            u_right_obs=m_u_right[static_cand] if (stage1_stereo_ba and m_u_right is not None) else None,
                            baseline=calib.baseline if stage1_stereo_ba else 0.0,
                        )
                        t_stage1_pose_ms = (time.perf_counter() - t_s1) * 1000.0
                        if init_det.get("success", False) and float(np.linalg.norm(init_det["pose_4x4"][:3, 3])) <= 6.0:
                            T_rel_init = init_det["pose_4x4"]
                            static_inlier_mask[static_cand] = inl_static_sub

                    T_global_init = T_global @ T_rel_init
                    T_curr_from_t1 = np.linalg.inv(T_rel_init)
                    need_2d_vecs = (
                        ((rel_motion_enabled and rel_motion_mode == "chi2") or coherence_enabled)
                        and compute_reproj_vecs_fn is not None
                    )
                    residual_vecs: Optional[np.ndarray] = None
                    ray_sens: Optional[np.ndarray] = None
                    depths_ref: Optional[np.ndarray] = None
                    if need_2d_vecs:
                        residual_vecs = compute_reproj_vecs_fn(m_pts3d, m_pts2d_curr, T_curr_from_t1, K)
                        fin_v = np.all(np.isfinite(residual_vecs), axis=1)
                        residuals = np.full(len(residual_vecs), np.inf, dtype=np.float64)
                        if np.any(fin_v):
                            residuals[fin_v] = np.linalg.norm(residual_vecs[fin_v], axis=1)
                        if depth_cov_enabled and compute_ray_sens_fn is not None:
                            ray_sens = compute_ray_sens_fn(m_pts3d, T_curr_from_t1, K, calib.baseline)
                            depths_ref = np.asarray(m_pts3d[:, 2], dtype=np.float64).copy()
                    else:
                        residuals = compute_reproj_res_fn(m_pts3d, m_pts2d_curr, T_curr_from_t1, K)

                    # Upgrade to exact 3-frame residual e = ||pi(T_{t<-t-2} X_{t-2}) - x_t|| where available
                    has_t2_mask = np.zeros(n_temp, dtype=bool)
                    if T_global_prev2 is not None and len(landmark_t2_valid) == len(pts3d_prev):
                        has_t2 = landmark_t2_valid[m_idx_prev]
                        if np.any(has_t2):
                            has_t2_mask = np.asarray(has_t2, dtype=bool)
                            T_curr_from_t2 = np.linalg.inv(T_global_init) @ T_global_prev2
                            pts3d_t2_sub = landmark_t2_pts3d[m_idx_prev[has_t2_mask]]
                            if need_2d_vecs and residual_vecs is not None:
                                vecs_t2 = compute_reproj_vecs_fn(
                                    pts3d_t2_sub,
                                    m_pts2d_curr[has_t2_mask],
                                    T_curr_from_t2,
                                    K,
                                )
                                residual_vecs[has_t2_mask] = vecs_t2
                                fin_t2 = np.all(np.isfinite(vecs_t2), axis=1)
                                res_t2 = np.full(len(vecs_t2), np.inf, dtype=np.float64)
                                if np.any(fin_t2):
                                    res_t2[fin_t2] = np.linalg.norm(vecs_t2[fin_t2], axis=1)
                                residuals[has_t2_mask] = res_t2
                                if depth_cov_enabled and compute_ray_sens_fn is not None and ray_sens is not None and depths_ref is not None:
                                    ray_sens[has_t2_mask] = compute_ray_sens_fn(
                                        pts3d_t2_sub,
                                        T_curr_from_t2,
                                        K,
                                        calib.baseline,
                                    )
                                    depths_ref[has_t2_mask] = pts3d_t2_sub[:, 2]
                            else:
                                residuals[has_t2_mask] = compute_reproj_res_fn(
                                    pts3d_t2_sub,
                                    m_pts2d_curr[has_t2_mask],
                                    T_curr_from_t2,
                                    K,
                                )

                    residuals_for_filter = residuals
                    centered_vecs_for_filter: Optional[np.ndarray] = residual_vecs
                    if rel_motion_enabled:
                        if rel_motion_mode == "chi2" and compute_chi2_fn is not None and residual_vecs is not None:
                            residuals_for_filter, rel_diag = compute_chi2_fn(
                                residual_vecs=residual_vecs,
                                static_inlier_mask=static_inlier_mask,
                                has_t2=has_t2_mask,
                                min_sigma_px=stat_min_sigma_px,
                                min_static_anchors=min_static_anchors,
                                ray_sensitivity=ray_sens,
                                depths_ref=depths_ref,
                                disparity_sigma_px=disp_sigma_px,
                                depth_far_m=depth_far_m,
                                depth_far_alpha=depth_far_alpha,
                                fallback_sigma_px=fallback_sigma_px,
                            )
                            e_base_px = float(rel_diag.get("e_base_eff", 0.0))
                            if "centered_vecs" in rel_diag:
                                centered_vecs_for_filter = rel_diag["centered_vecs"]

                    moving_inst_ids_for_mask: Optional[list[int]] = None
                    if use_stateful_filter and filter_dynamic_stateful_fn is not None:
                        dyn_out = filter_dynamic_stateful_fn(
                            dyn_mask_curr,
                            residuals_for_filter,
                            self.cfg,
                            pts2d=m_pts2d_curr,
                            instance_ids=inst_ids_curr,
                            residual_vecs=centered_vecs_for_filter,
                            prior_log_odds=prior_lo_matched,
                        )
                        is_moving_kpts = dyn_out.is_moving
                        icp_eligible_kpts = dyn_out.icp_eligible
                        core_mask_kpts = dyn_out.core_mask_kpts
                        moving_inst_ids_for_mask = dyn_out.moving_instance_ids
                        inst_log_odds_curr = dyn_out.instance_log_odds
                    else:
                        is_moving_kpts = filter_dynamic_fn(
                            dyn_mask_curr,
                            residuals_for_filter,
                            self.cfg,
                            pts2d=m_pts2d_curr,
                            instance_ids=inst_ids_curr,
                        )
                    M_moving, M_parked = build_motion_masks_fn(
                        dyn_mask_curr,
                        m_pts2d_curr,
                        is_moving_kpts,
                        instance_ids=inst_ids_curr,
                        dilation=moving_dilation,
                        moving_instance_ids=moving_inst_ids_for_mask,
                    )
                    M_moving_curr = M_moving
                    M_parked_curr = M_parked
                    moving_ratio = float(compute_mask_ratio_fn(M_moving))
                    parked_kept = float(compute_mask_ratio_fn(M_parked))

                    if sem_mode == "hard_temporal":
                        # M2: hard-drop moving dynamic keypoints, keep parked cars 100%
                        keep_mask = compute_keep_mask_fn(
                            m_pts2d_curr, dyn_mask_curr, is_moving_kpts, self.cfg, apply_dilation=False
                        )
                    elif sem_mode in ("soft_weight", "motion_comp") and compute_soft_weights_fn is not None:
                        # M2b / M3 : preserve feature count and assign continuous weights W
                        keep_mask = np.ones(n_temp, dtype=bool)
                        if soft_weight_enabled:
                            soft_weights_kpts = compute_soft_weights_fn(
                                C=conf_curr,
                                labels=sem_labels_map,
                                is_moving=is_moving_kpts,
                                cfg=self.cfg,
                                pts2d=m_pts2d_curr,
                            )
                            w_mean = float(np.mean(soft_weights_kpts)) if len(soft_weights_kpts) > 0 else 1.0

                        # M3 : Per-object 6-DoF ICP motion compensation -> pseudo-static BA term
                        if (
                            sem_mode == "motion_comp"
                            and motion_comp_enabled
                            and compensate_rigid_objects_fn is not None
                            and inst_ids_curr is not None
                            and sem_labels_matched is not None
                            and np.any(is_moving_kpts)
                        ):
                            kp_to_stereo_curr = {
                                int(kp_id): pos for pos, kp_id in enumerate(valid_stereo_idx_l)
                            }
                            m_pts3d_curr_valid = np.zeros((n_temp, 3), dtype=np.float64)
                            m_has_curr_3d = np.zeros(n_temp, dtype=bool)
                            for k_m in range(n_temp):
                                s_pos = kp_to_stereo_curr.get(int(m_idx_curr[k_m]))
                                if s_pos is not None:
                                    m_pts3d_curr_valid[k_m] = pts3d_curr[s_pos]
                                    m_has_curr_3d[k_m] = True

                            inst_kpts = sample_at_fn(inst_ids_curr, m_pts2d_curr, fill_value=0).astype(np.int32)
                            comp_res = compensate_rigid_objects_fn(
                                m_pts3d_prev=m_pts3d,
                                m_pts2d_curr=m_pts2d_curr,
                                m_pts3d_curr_valid=m_pts3d_curr_valid,
                                m_has_curr_3d=m_has_curr_3d,
                                is_moving=is_moving_kpts,
                                instance_ids_kpts=inst_kpts,
                                class_ids_kpts=sem_labels_matched.astype(np.int32),
                                T_rel_init=T_rel_init,
                                cfg=self.cfg,
                                base_weights=soft_weights_kpts,
                                icp_eligible=icp_eligible_kpts,
                                core_mask_kpts=core_mask_kpts,
                                K=K,
                                baseline_m=calib.baseline,
                                m_u_right_curr=m_u_right if refine_obj_stereo else None,
                            )
                            comp_mask = comp_res["comp_mask"]
                            comp_indices_arr = comp_res.get("comp_indices")
                            num_compensated = int(np.sum(comp_mask))
                            if num_compensated > 0:
                                comp_pts3d = comp_res["pts3d_comp"]
                                comp_pts2d = comp_res["pts2d_comp"]
                                comp_weights = comp_res["weights_comp"]
                                # Route compensated points exclusively into Hybrid BA's compensated term
                                keep_mask = ~comp_mask

                        if sem_mode == "motion_comp" and drop_uncomp_moving and np.any(is_moving_kpts):
                            uncomp_mov = np.asarray(is_moving_kpts, dtype=bool) & (~comp_mask)
                            cand_keep = keep_mask & (~uncomp_mov)
                            if int(np.sum(cand_keep)) >= 15:
                                keep_mask = cand_keep

                num_dynamic_rejected = int(np.sum((~keep_mask) & (~comp_mask)))
                kp_status[(~keep_mask) & (~comp_mask)] = KP_DYNAMIC_REJECTED
                if np.any(comp_mask):
                    kp_status[comp_mask] = KP_MOTION_COMPENSATED

            # 4) Pose Estimation & Motion-Only Hybrid BA 
            t0 = time.perf_counter()
            protected_init_used = False
            n_kept = int(np.sum(keep_mask))
            inlier_mask_full = np.zeros(n_temp, dtype=bool)
            t_ransac_stage2 = 0.0
            t_ba_stage2 = 0.0
            if n_kept >= 6:
                kept_lbls = sem_labels_matched[keep_mask] if sem_labels_matched is not None else None
                kept_weights = soft_weights_kpts[keep_mask] if soft_weights_kpts is not None else None
                kept_u_r: Optional[np.ndarray] = None
                comp_u_r: Optional[np.ndarray] = None
                if stereo_ba_enabled and m_u_right is not None:
                    kept_u_r = m_u_right[keep_mask]
                    if comp_pts3d is not None and comp_indices_arr is not None and len(comp_indices_arr) == len(comp_pts3d):
                        comp_u_r = m_u_right[comp_indices_arr]
                _, _, inlier_sub, details = estimate_pose(
                    pts3d=m_pts3d[keep_mask],
                    pts2d=m_pts2d_curr[keep_mask],
                    K=K,
                    W=kept_weights,
                    cfg=self.cfg,
                    semantic_labels=kept_lbls,
                    compensated_pts3d=comp_pts3d,
                    compensated_pts2d=comp_pts2d,
                    compensated_weights=comp_weights,
                    return_details=True,
                    u_right_obs=kept_u_r,
                    compensated_u_right=comp_u_r,
                    baseline=calib.baseline if stereo_ba_enabled else 0.0,
                )
                pose_rel = details["pose_4x4"]
                protected_init_used = bool(details.get("protected_init_used", False))
                step_norm = float(np.linalg.norm(pose_rel[:3, 3]))
                if not details.get("success", False) or step_norm > 6.0:
                    pose_rel = T_prev_rel.copy()
                else:
                    T_prev_rel = pose_rel.copy()

                inlier_mask_full[keep_mask] = inlier_sub
                if np.any(comp_mask):
                    comp_gate = float(mc_subcfg.get("comp_reproj_gate_px", 0.0))
                    if comp_gate > 0.0 and comp_pts3d is not None and comp_pts2d is not None:
                        T_c_from_p = np.linalg.inv(pose_rel)
                        p_cam = (comp_pts3d @ T_c_from_p[:3, :3].T) + T_c_from_p[:3, 3]
                        z_c = p_cam[:, 2]
                        ok_c = np.zeros(len(comp_pts3d), dtype=bool)
                        vz = z_c > 0.1
                        if np.any(vz):
                            u_c = K[0, 0] * (p_cam[vz, 0] / z_c[vz]) + K[0, 2]
                            v_c = K[1, 1] * (p_cam[vz, 1] / z_c[vz]) + K[1, 2]
                            r_thresh = float(self.cfg.get("ransac", {}).get("reproj_thresh", 2.0))
                            ok_c[vz] = np.hypot(u_c - comp_pts2d[vz, 0], v_c - comp_pts2d[vz, 1]) <= r_thresh
                        comp_indices = (
                            comp_indices_arr
                            if comp_indices_arr is not None and len(comp_indices_arr) == len(ok_c)
                            else np.where(comp_mask)[0]
                        )
                        if len(comp_indices) == len(ok_c):
                            inlier_mask_full[comp_indices] = ok_c
                        else:
                            inlier_mask_full[comp_mask] = True
                    else:
                        inlier_mask_full[comp_mask] = True
                kp_status[keep_mask & (~inlier_mask_full)] = KP_GEOMETRIC_OUTLIER
                moving_outliers = keep_mask & on_dyn_kpts & is_moving_kpts & (~inlier_mask_full)
                if np.any(moving_outliers):
                    kp_status[moving_outliers] = KP_DYNAMIC_REJECTED
                parked_inliers = keep_mask & on_dyn_kpts & (~is_moving_kpts) & inlier_mask_full
                if np.any(parked_inliers):
                    kp_status[parked_inliers] = KP_PARKED_CAR_RETAINED
                    num_parked_retained = int(np.sum(parked_inliers))
                hess_cond = float(details.get("hessian_cond", 1.0))
                hess_rank = int(details.get("hessian_rank", 6))
                reproj_errs = details.get("reproj_errors", np.zeros(n_kept))
                mean_reproj = float(np.mean(reproj_errs[inlier_sub])) if np.any(inlier_sub) else 0.0
                t_ransac_stage2 = float(details.get("t_ransac_ms", 0.0))
                t_ba_stage2 = float(details.get("t_ba_ms", 0.0))
            else:
                pose_rel = T_prev_rel.copy()
                kp_status[keep_mask] = KP_GEOMETRIC_OUTLIER
                hess_cond = float("inf")
                hess_rank = 0
                mean_reproj = 0.0
                t_ransac_stage2 = (time.perf_counter() - t0) * 1000.0

            t_pose = t_stage1_pose_ms + t_ransac_stage2
            t_ba = t_ba_stage2

            # Shift t-2 pose before accumulating T_global(t)
            T_global_prev2 = T_global.copy()
            T_global = T_global @ pose_rel
            pred_history.append(T_global.copy())

            rpe_step_m = 0.0
            ate_rmse_so_far = 0.0
            if pose_gt_rel is not None:
                gt_history.append(pose_gt_rel.copy())
                if len(gt_history) >= 2:
                    dG = np.linalg.inv(gt_history[-2]) @ gt_history[-1]
                    dP = np.linalg.inv(pred_history[-2]) @ pred_history[-1]
                    rpe_step_m = float(np.linalg.norm((np.linalg.inv(dG) @ dP)[:3, 3]))
                if (
                    live_ate_interval > 0
                    and len(gt_history) >= 3
                    and (((idx - self.start_frame) % live_ate_interval == 0) or (idx == self.end_frame - 1))
                ):
                    gt_arr = np.asarray(gt_history, dtype=np.float64)
                    pred_arr = np.asarray(pred_history, dtype=np.float64)
                    align_mode = str(self.cfg.get("evaluation", {}).get("align", "se3"))
                    ate_res = compute_ate(gt_arr, pred_arr, align=align_mode)
                    last_ate_rmse = float(ate_res["rmse"])
                ate_rmse_so_far = last_ate_rmse

            # Update reference state & 3-frame landmark ancestry for next frame (t+1)
            if len(pts3d_curr) >= 6:
                next_t2_pts3d = np.zeros((len(pts3d_curr), 3), dtype=np.float64)
                next_t2_valid = np.zeros(len(pts3d_curr), dtype=bool)
                next_log_odds = np.zeros((len(pts3d_curr),), dtype=np.float64)
                kp_to_stereo: dict[int, int] = {}
                if n_temp > 0 and len(valid_stereo_idx_l) > 0:
                    kp_to_stereo = {int(kp_id): pos for pos, kp_id in enumerate(valid_stereo_idx_l)}
                    for k_m in range(n_temp):
                        s_pos = kp_to_stereo.get(int(m_idx_curr[k_m]))
                        if s_pos is not None:
                            next_t2_pts3d[s_pos] = m_pts3d[k_m]
                            next_t2_valid[s_pos] = True
                            if log_odds_enabled and prior_lo_matched is not None:
                                next_log_odds[s_pos] = lo_decay_cfg * float(prior_lo_matched[k_m])
                if (
                    log_odds_enabled
                    and inst_log_odds_curr
                    and inst_ids_curr is not None
                    and sample_at_fn is not None
                    and len(pts2d_curr_stereo) == len(pts3d_curr)
                ):
                    stereo_inst = sample_at_fn(inst_ids_curr, pts2d_curr_stereo, fill_value=0)
                    for iid_k, lo_val in inst_log_odds_curr.items():
                        next_log_odds[stereo_inst == iid_k] = lo_val
                pts3d_prev = pts3d_curr
                pts2d_prev = pts2d_curr_stereo
                desc_prev = desc_curr_stereo
                landmark_t2_pts3d = next_t2_pts3d
                landmark_t2_valid = next_t2_valid
                landmark_log_odds_prev = next_log_odds
            p_dyn_prev = p_dyn_curr if not sem_skipped else None
            m_moving_prev = M_moving_curr if not sem_skipped else None

            t_total = (time.perf_counter() - t_frame_start) * 1000.0
            fps = 1000.0 / max(t_total, 1e-3)

            yield FrameResult(
                frame_idx=idx,
                timestamp=frame_pair.timestamp,
                pose_pred=T_global.copy(),
                pose_gt=pose_gt_rel.copy() if pose_gt_rel is not None else None,
                image_left=img_l,
                kps_left=kpts_l,
                pts_2d_matched=m_pts2d_curr,
                pts_2d_prev_matched=m_pts2d_prev,
                inlier_mask=inlier_mask_full,
                kp_status=kp_status,
                num_features=len(kpts_l),
                num_stereo=len(pts3d_curr),
                num_temporal=n_temp,
                num_inliers=int(np.sum(inlier_mask_full)),
                hessian_cond=hess_cond if np.isfinite(hess_cond) else 1e6,
                hessian_rank=hess_rank,
                mean_reproj_error=mean_reproj,
                ate_rmse_so_far=ate_rmse_so_far,
                rpe_step_m=rpe_step_m,
                runtime_ms={
                    "t_feat": t_feat,
                    "t_seg": t_seg,
                    "t_match": t_match,
                    "t_tri": t_tri,
                    "t_pose": t_pose,
                    "t_ba": t_ba,
                    "t_total": t_total,
                    "fps": fps,
                },
                semantic_labels=sem_labels_map,
                instance_ids=inst_ids_curr,
                dynamic_mask=dyn_mask_curr,
                moving_mask=M_moving_curr,
                parked_mask=M_parked_curr,
                p_dyn=p_dyn_curr,
                mask_ratio=m_ratio,
                moving_ratio=moving_ratio,
                parked_kept=parked_kept,
                num_dynamic_rejected=num_dynamic_rejected,
                num_parked_retained=num_parked_retained,
                num_compensated=num_compensated,
                w_mean=w_mean,
                semantic_skipped=sem_skipped,
                protected_init_used=protected_init_used,
                e_base_px=e_base_px,
            )
        finally:
            stop_evt.set()
            while not prefetch_q.empty():
                try:
                    prefetch_q.get_nowait()
                except queue.Empty:
                    break
            prefetch_thread.join(timeout=1.0)
            feat_pool.shutdown(wait=False)

    def run(self, output_dir: Optional[Path] = None) -> PipelineRunSummary:
        """Run the full pipeline over `[start_frame, end_frame)` and optionally save run artifacts (`PROJECT_DEFINITION.md §3.4`).

        Args:
            output_dir: Optional output directory for `poses_pred.txt`, `metrics.json`,
                `per_frame.csv`, and `config.yaml`.

        Returns:
            `PipelineRunSummary` containing trajectories, per-frame records, and aggregate metrics.
        """
        poses_pred_list: list[np.ndarray] = []
        poses_gt_list: list[np.ndarray] = []
        per_frame_records: list[dict[str, Any]] = []

        for res in self.step(live_ate_interval=25):
            poses_pred_list.append(res.pose_pred)
            if res.pose_gt is not None:
                poses_gt_list.append(res.pose_gt)

            per_frame_records.append(
                {
                    "frame_idx": res.frame_idx,
                    "timestamp": round(res.timestamp, 6),
                    "num_features": res.num_features,
                    "num_stereo": res.num_stereo,
                    "num_temporal": res.num_temporal,
                    "inliers": res.num_inliers,
                    "hessian_cond": round(res.hessian_cond, 4),
                    "hessian_rank": res.hessian_rank,
                    "mean_reproj_error": round(res.mean_reproj_error, 4),
                    "ate_rmse_so_far": round(res.ate_rmse_so_far, 4),
                    "rpe_step_m": round(res.rpe_step_m, 4),
                    "mask_ratio": round(res.mask_ratio, 5),
                    "moving_ratio": round(res.moving_ratio, 5),
                    "parked_kept": round(res.parked_kept, 5),
                    "num_dynamic_rejected": res.num_dynamic_rejected,
                    "num_parked_retained": res.num_parked_retained,
                    "num_compensated": res.num_compensated,
                    "w_mean": round(res.w_mean, 4),
                    "semantic_skipped": res.semantic_skipped,
                    "protected_init_used": res.protected_init_used,
                    "e_base_px": round(res.e_base_px, 4),
                    "t_feat_ms": round(res.runtime_ms.get("t_feat", 0.0), 3),
                    "t_seg_ms": round(res.runtime_ms.get("t_seg", 0.0), 3),
                    "t_match_ms": round(res.runtime_ms.get("t_match", 0.0), 3),
                    "t_tri_ms": round(res.runtime_ms.get("t_tri", 0.0), 3),
                    "t_pose_ms": round(res.runtime_ms.get("t_pose", 0.0), 3),
                    "t_ba_ms": round(res.runtime_ms.get("t_ba", 0.0), 3),
                    "t_total_ms": round(res.runtime_ms.get("t_total", 0.0), 3),
                    "fps": round(res.runtime_ms.get("fps", 0.0), 2),
                }
            )

        poses_pred_arr = np.asarray(poses_pred_list, dtype=np.float64)
        poses_gt_arr = (
            np.asarray(poses_gt_list, dtype=np.float64)
            if len(poses_gt_list) == len(poses_pred_list)
            else None
        )

        # Aggregate evaluation metrics (ATE, RPE, Diagnostics, Runtime)
        align_mode = str(self.cfg.get("evaluation", {}).get("align", "se3"))
        ate_summary: dict[str, Any] = {}
        rpe_summary: dict[str, Any] = {}
        diag_summary: dict[str, Any] = {}

        if poses_gt_arr is not None and len(poses_pred_arr) >= 3:
            ate_raw = compute_ate(poses_gt_arr, poses_pred_arr, align=align_mode)
            ate_summary = {
                k: v for k, v in ate_raw.items() if k not in ("per_frame_errors", "aligned_positions")
            }
            rpe_raw = compute_rpe(poses_gt_arr, poses_pred_arr)
            rpe_summary = {
                k: v for k, v in rpe_raw.items() if k not in ("per_frame_trans", "per_frame_rot")
            }
            diag_summary = summarize_diagnostics(
                gt_poses=poses_gt_arr,
                pred_poses=poses_pred_arr,
                per_frame_records=per_frame_records,
            )

        total_ms_arr = (
            np.asarray([r["t_total_ms"] for r in per_frame_records], dtype=np.float64)
            if per_frame_records
            else np.zeros(0, dtype=np.float64)
        )
        mean_total_ms = float(np.mean(total_ms_arr)) if len(total_ms_arr) > 0 else 0.0
        median_total_ms = float(np.median(total_ms_arr)) if len(total_ms_arr) > 0 else 0.0
        p95_total_ms = float(np.percentile(total_ms_arr, 95)) if len(total_ms_arr) > 0 else 0.0
        std_total_ms = float(np.std(total_ms_arr)) if len(total_ms_arr) > 0 else 0.0
        mean_fps = 1000.0 / max(mean_total_ms, 1e-3) if mean_total_ms > 0 else 0.0

        mean_feat_ms = round(float(np.mean([r["t_feat_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0
        mean_seg_ms = round(float(np.mean([r["t_seg_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0
        mean_match_ms = round(float(np.mean([r["t_match_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0
        mean_tri_ms = round(float(np.mean([r["t_tri_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0
        mean_pose_ms = round(float(np.mean([r["t_pose_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0
        mean_ba_ms = round(float(np.mean([r["t_ba_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0

        runtime_summary = {
            "mean_ms": round(mean_total_ms, 3),
            "median_ms": round(median_total_ms, 3),
            "p95_ms": round(p95_total_ms, 3),
            "std_ms": round(std_total_ms, 3),
            "fps": round(mean_fps, 2),
            "mean_total_ms": round(mean_total_ms, 3),
            "mean_fps": round(mean_fps, 2),
            "mean_feat_ms": mean_feat_ms,
            "mean_seg_ms": mean_seg_ms,
            "mean_match_ms": mean_match_ms,
            "mean_tri_ms": mean_tri_ms,
            "mean_pose_ms": mean_pose_ms,
            "mean_ba_ms": mean_ba_ms,
            "breakdown": {
                "t_feat": mean_feat_ms,
                "t_seg": mean_seg_ms,
                "t_match": mean_match_ms,
                "t_tri": mean_tri_ms,
                "t_pose": mean_pose_ms,
                "t_ba": mean_ba_ms,
                "t_total": round(mean_total_ms, 3),
            },
        }

        repro_meta = _collect_reproducibility_metadata(self.cfg, align_mode)
        metrics = {
            "method": self.cfg.get("method", "M1_baseline"),
            "num_frames": len(poses_pred_arr),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "ate": ate_summary,
            "rpe": rpe_summary,
            "diagnostics": diag_summary,
            "runtime": runtime_summary,
            **repro_meta,
        }

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            save_kitti_poses(poses_pred_arr, out_path / "poses_pred.txt")

            with (out_path / "metrics.json").open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

            if per_frame_records:
                fieldnames = list(per_frame_records[0].keys())
                with (out_path / "per_frame.csv").open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(per_frame_records)

            clean_cfg = {k: v for k, v in self.cfg.items() if not str(k).startswith("_")}
            with (out_path / "config.yaml").open("w", encoding="utf-8") as f:
                yaml.safe_dump(clean_cfg, f, sort_keys=False)

            seq_dir = getattr(self.sequence, "seq_dir", None)
            seq_name = Path(seq_dir).name if seq_dir is not None else type(self.sequence).__name__
            (out_path / "run.log").write_text(
                _format_run_log(metrics, seq_name=seq_name, output_dir=out_path),
                encoding="utf-8",
            )

        return PipelineRunSummary(
            poses_pred=poses_pred_arr,
            poses_gt=poses_gt_arr,
            per_frame_records=per_frame_records,
            metrics=metrics,
        )
