"""Stereo Visual Odometry baseline package (`stereo_vo`).

Exposes:
    - Data & calibration loaders (`FR-1..FR-3`, `FR-22`)
    - Feature extraction & semantic saliency sampling (`FR-4, FR-5`)
    - Stereo matching, triangulation & temporal matching (`FR-6..FR-8`)
    - Protected RANSAC pose estimation & Hybrid Bundle Adjustment (`FR-9, FR-20, FR-21`)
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
