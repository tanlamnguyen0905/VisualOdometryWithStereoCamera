"""Stereo Visual Odometry baseline package (stereo_vo).

Exposes KITTI data/calibration loaders (FR-1..FR-3) and core VO pipeline modules.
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

__all__ = [
    "KittiStereoSequence",
    "StereoCalibration",
    "StereoFramePair",
    "load_kitti_poses",
    "load_kitti_timestamps",
    "parse_kitti_calib",
    "save_kitti_poses",
]

