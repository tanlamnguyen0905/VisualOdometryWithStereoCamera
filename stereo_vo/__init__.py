"""Stereo Visual Odometry core geometry package (`stereo_vo`).

Exposes:
    - KITTI stereo sequence and calibration loaders (`dataset.py`)
    - Feature extraction and semantic saliency grid-NMS (`feature_extraction.py`, `saliency.py`)
    - Rectified stereo matching, triangulation, and temporal matching (`stereo_matching.py`, `triangulation.py`, `temporal_matching.py`)
    - PnP RANSAC pose estimation and 2-view Motion-Only Hybrid BA (`pose_estimation.py`, `pipeline.py`)
"""

from __future__ import annotations

from stereo_vo.dataset import (
    KittiStereoSequence,
    StereoCalibration,
    StereoFramePair,
    load_kitti_poses,
    load_kitti_timestamps,
    parse_kitti_calib,
    save_kitti_poses,
)
from stereo_vo.feature_extraction import extract
from stereo_vo.pipeline import FrameResult, PipelineRunSummary, StereoVOPipeline
from stereo_vo.pose_estimation import estimate, project_points, refine_hybrid_ba
from stereo_vo.saliency import compute_gradient_magnitude, rho, saliency_weighted_nms
from stereo_vo.stereo_matching import match_stereo
from stereo_vo.temporal_matching import match_temporal
from stereo_vo.triangulation import triangulate_stereo

__all__ = [
    "FrameResult",
    "KittiStereoSequence",
    "PipelineRunSummary",
    "StereoCalibration",
    "StereoFramePair",
    "StereoVOPipeline",
    "compute_gradient_magnitude",
    "estimate",
    "extract",
    "load_kitti_poses",
    "load_kitti_timestamps",
    "match_stereo",
    "match_temporal",
    "parse_kitti_calib",
    "project_points",
    "refine_hybrid_ba",
    "rho",
    "saliency_weighted_nms",
    "save_kitti_poses",
    "triangulate_stereo",
]
