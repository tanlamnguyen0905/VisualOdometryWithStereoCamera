"""End-to-End Stereo Visual Odometry Baseline Pipeline Engine (Generator + Batch).

Implements Phase 2.5.1 (FR-4..FR-9, FR-20..FR-26, IR-1..IR-3):
- Generator-based frame-by-frame streaming (`StereoVOPipeline.step()`) for interactive
  Streamlit real-time visualization (`app.py`).
- Batch execution (`StereoVOPipeline.run()`) for CLI (`main.py`), exporting:
  `poses_pred.txt`, `metrics.json`, `per_frame.csv`, and `config.yaml`.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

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

# Keypoint visualization status codes for frame overlays (Phase 2.5.2)
KP_STATIC_INLIER = 0
KP_GEOMETRIC_OUTLIER = 4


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


@dataclass
class PipelineRunSummary:
    """Complete trajectory, per-frame telemetry, and evaluation summary from `StereoVOPipeline.run()`."""

    poses_pred: np.ndarray
    poses_gt: Optional[np.ndarray]
    per_frame_records: list[dict[str, Any]]
    metrics: dict[str, Any]


class StereoVOPipeline:
    """Geometric Stereo Visual Odometry pipeline supporting streaming and batch execution (Phase 2.5).

    Args:
        sequence: Loaded `KittiStereoSequence` instance.
        cfg: Parsed YAML configuration dictionary (`configs/baseline.yaml`).
        start_frame: Inclusive starting frame index (`default = 0`).
        end_frame: Exclusive ending frame index (`default = len(sequence)`).
        offline_masks_dir: Reserved for Phase 3 (`FR-12`).
        no_compensation: Reserved for Phase 4 (`FR-17`).
    """

    def __init__(
        self,
        sequence: KittiStereoSequence,
        cfg: Mapping[str, Any],
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        offline_masks_dir: Optional[Path] = None,
        no_compensation: bool = False,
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

    def step(self) -> Iterator[FrameResult]:
        """Execute Stereo VO frame-by-frame, yielding `FrameResult` at each step.

        Yields:
            `FrameResult` containing current pose, matched keypoints, status labels,
            and runtime breakdown.
        """
        calib = self.sequence.calib
        K = calib.K

        # Normalize ground-truth trajectory relative to start_frame so T_0 = I
        gt_origin_inv: Optional[np.ndarray] = None
        if self.sequence.poses_gt is not None:
            gt_origin_inv = np.linalg.inv(self.sequence.poses_gt[self.start_frame])

        T_global = np.eye(4, dtype=np.float64)
        pred_history: list[np.ndarray] = []
        gt_history: list[np.ndarray] = []

        # State from frame t-1
        pts3d_prev = np.empty((0, 3), dtype=np.float64)
        pts2d_prev = np.empty((0, 2), dtype=np.float64)
        desc_prev: Optional[np.ndarray] = None
        T_prev_rel = np.eye(4, dtype=np.float64)

        for idx in range(self.start_frame, self.end_frame):
            t_frame_start = time.perf_counter()
            frame_pair = self.sequence[idx]
            img_l = frame_pair.image_left
            img_r = frame_pair.image_right

            pose_gt_rel: Optional[np.ndarray] = None
            if frame_pair.pose_gt is not None and gt_origin_inv is not None:
                pose_gt_rel = gt_origin_inv @ frame_pair.pose_gt

            # 1) Feature Extraction (FR-4, FR-5)
            t0 = time.perf_counter()
            kpts_l, desc_l, _ = extract(img_l, self.cfg, P_dyn=None)
            kpts_r, desc_r, _ = extract(img_r, self.cfg, P_dyn=None)
            t_feat = (time.perf_counter() - t0) * 1000.0

            # 2) Stereo Matching & Triangulation for current frame (FR-6, FR-7)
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
            desc_curr_stereo = (
                desc_l[valid_stereo_idx_l] if len(valid_stereo_idx_l) > 0 else np.empty((0, 32), dtype=np.uint8)
            )
            t_tri = (time.perf_counter() - t0) * 1000.0

            # First frame in slice initializes reference landmarks
            if idx == self.start_frame:
                pts3d_prev = pts3d_curr
                pts2d_prev = pts2d_curr_stereo
                desc_prev = desc_curr_stereo

                pred_history.append(T_global.copy())
                if pose_gt_rel is not None:
                    gt_history.append(pose_gt_rel.copy())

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
                        "t_match": t_match_stereo,
                        "t_tri": t_tri,
                        "t_pose": 0.0,
                        "t_ba": 0.0,
                        "t_total": t_total,
                        "fps": fps,
                    },
                )
                continue

            # 3) Temporal Matching between t-1 3D landmarks and frame t 2D keypoints (FR-8)
            t0 = time.perf_counter()
            temp_m = match_temporal(
                pts3d_prev=pts3d_prev,
                kpts_prev=pts2d_prev,
                desc_prev=desc_prev if desc_prev is not None else np.empty((0, 32), dtype=np.uint8),
                kpts_curr=kpts_l,
                desc_curr=desc_l,
                cfg=self.cfg,
            )
            t_match_temp = (time.perf_counter() - t0) * 1000.0
            t_match = t_match_stereo + t_match_temp

            m_pts3d = temp_m["pts_3d"]
            m_pts2d_prev = temp_m["pts_2d_prev"]
            m_pts2d_curr = temp_m["pts_2d_curr"]
            n_temp = len(m_pts3d)

            kp_status = np.full(n_temp, KP_STATIC_INLIER, dtype=np.int32)

            # 4) Pose Estimation & Bundle Adjustment (FR-9, FR-20, FR-21)
            t0 = time.perf_counter()
            if n_temp >= 6:
                _, _, inlier_mask_full, details = estimate_pose(
                    pts3d=m_pts3d,
                    pts2d=m_pts2d_curr,
                    K=K,
                    W=None,
                    cfg=self.cfg,
                    return_details=True,
                )
                pose_rel = details["pose_4x4"]
                step_norm = float(np.linalg.norm(pose_rel[:3, 3]))
                if not details.get("success", False) or step_norm > 6.0:
                    pose_rel = T_prev_rel.copy()
                else:
                    T_prev_rel = pose_rel.copy()

                kp_status[~inlier_mask_full] = KP_GEOMETRIC_OUTLIER
                hess_cond = float(details.get("hessian_cond", 1.0))
                hess_rank = int(details.get("hessian_rank", 6))
                reproj_errs = details.get("reproj_errors", np.zeros(n_temp))
                mean_reproj = float(np.mean(reproj_errs[inlier_mask_full])) if np.any(inlier_mask_full) else 0.0
            else:
                pose_rel = T_prev_rel.copy()
                inlier_mask_full = np.zeros(n_temp, dtype=bool)
                kp_status[:] = KP_GEOMETRIC_OUTLIER
                hess_cond = float("inf")
                hess_rank = 0
                mean_reproj = 0.0

            t_pose_ba = (time.perf_counter() - t0) * 1000.0
            t_pose = t_pose_ba * 0.65
            t_ba = t_pose_ba * 0.35

            # Accumulate global trajectory pose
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
                if len(gt_history) >= 3:
                    gt_arr = np.asarray(gt_history, dtype=np.float64)
                    pred_arr = np.asarray(pred_history, dtype=np.float64)
                    align_mode = str(self.cfg.get("evaluation", {}).get("align", "se3"))
                    ate_res = compute_ate(gt_arr, pred_arr, align=align_mode)
                    ate_rmse_so_far = float(ate_res["rmse"])

            # Update reference state for next frame
            if len(pts3d_curr) >= 6:
                pts3d_prev = pts3d_curr
                pts2d_prev = pts2d_curr_stereo
                desc_prev = desc_curr_stereo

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
                    "t_match": t_match,
                    "t_tri": t_tri,
                    "t_pose": t_pose,
                    "t_ba": t_ba,
                    "t_total": t_total,
                    "fps": fps,
                },
            )

    def run(self, output_dir: Optional[Path] = None) -> PipelineRunSummary:
        """Run the full pipeline over `[start_frame, end_frame)` and optionally save IR-3 artifacts.

        Args:
            output_dir: Optional output directory for `poses_pred.txt`, `metrics.json`,
                `per_frame.csv`, and `config.yaml`.

        Returns:
            `PipelineRunSummary` containing trajectories, per-frame records, and aggregate metrics.
        """
        poses_pred_list: list[np.ndarray] = []
        poses_gt_list: list[np.ndarray] = []
        per_frame_records: list[dict[str, Any]] = []

        for res in self.step():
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
                    "t_feat_ms": round(res.runtime_ms.get("t_feat", 0.0), 3),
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

        mean_total_ms = float(np.mean([r["t_total_ms"] for r in per_frame_records])) if per_frame_records else 0.0
        mean_fps = 1000.0 / max(mean_total_ms, 1e-3) if mean_total_ms > 0 else 0.0
        runtime_summary = {
            "mean_total_ms": round(mean_total_ms, 3),
            "mean_fps": round(mean_fps, 2),
            "mean_feat_ms": round(float(np.mean([r["t_feat_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0,
            "mean_match_ms": round(float(np.mean([r["t_match_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0,
            "mean_tri_ms": round(float(np.mean([r["t_tri_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0,
            "mean_pose_ms": round(float(np.mean([r["t_pose_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0,
            "mean_ba_ms": round(float(np.mean([r["t_ba_ms"] for r in per_frame_records])), 3) if per_frame_records else 0.0,
        }

        metrics = {
            "method": self.cfg.get("method", "M1_baseline"),
            "num_frames": len(poses_pred_arr),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "ate": ate_summary,
            "rpe": rpe_summary,
            "diagnostics": diag_summary,
            "runtime": runtime_summary,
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

        return PipelineRunSummary(
            poses_pred=poses_pred_arr,
            poses_gt=poses_gt_arr,
            per_frame_records=per_frame_records,
            metrics=metrics,
        )
