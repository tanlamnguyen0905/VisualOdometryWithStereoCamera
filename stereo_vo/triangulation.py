"""Stereo 3D triangulation and depth recovery with object-size depth prior hook.

Implements FR-7 & FR-18 hook (docs/PROJECT_DEFINITION.md §4.1, §4.3-5 & §5.1).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from stereo_vo.dataset import StereoCalibration


def triangulate_stereo(
    pts_l: np.ndarray,
    disparities: np.ndarray,
    calib: StereoCalibration,
    cfg: Mapping[str, Any],
    depth_prior_fn: Optional[Callable[[np.ndarray, np.ndarray, Sequence[Any], StereoCalibration, Mapping[str, Any]], np.ndarray]] = None,
    semantic_bboxes: Optional[Sequence[Any]] = None,
) -> dict[str, np.ndarray]:
    """Recover 3D camera-frame coordinates `(X, Y, Z)` from rectified stereo matches (FR-7).

    Uses the pinhole stereo formula (`THEORY_NOTE.md §1.2`):
        `Z = (f * B) / d`,  `X = (u_L - cx) * Z / f`,  `Y = (v_L - cy) * Z / fy`
    and rejects invalid points outside `(min_depth, max_depth]` or with `d < min_disparity`.
    Includes a hook for object-size depth prior regularization (`FR-18`).

    Args:
        pts_l: Matched left keypoint pixel coordinates `(M, 2)` as `(u_L, v_L)`.
        disparities: Stereo disparities `d = u_L - u_R` of shape `(M,)`.
        calib: `StereoCalibration` instance providing `f, fy, cx, cy, baseline`.
        cfg: Full YAML configuration dict or `triangulation` sub-dict.
        depth_prior_fn: Optional callable `(depths, pts_l, bboxes, calib, cfg) -> regularized_depths`
            implementing `FR-18` (`semantic_vo/depth_prior.py`).
        semantic_bboxes: Optional sequence of semantic bounding boxes passed to `depth_prior_fn`.

    Returns:
        Dictionary containing:
            - `pts_3d`: `(M_valid, 3)` float64 3D points `(X, Y, Z)` in `cam0` coordinates
            - `pts_2d_l`: `(M_valid, 2)` float64 corresponding left pixel coordinates
            - `depths`: `(M_valid,)` float64 valid depths `Z` in meters
            - `valid_mask`: `(M,)` boolean mask of retained input correspondences
            - `valid_indices`: `(M_valid,)` int64 indices into `pts_l`
    """
    pts = np.asarray(pts_l, dtype=np.float64)
    disp = np.asarray(disparities, dtype=np.float64)
    if len(pts) == 0 or len(disp) == 0:
        return {
            "pts_3d": np.empty((0, 3), dtype=np.float64),
            "pts_2d_l": np.empty((0, 2), dtype=np.float64),
            "depths": np.empty((0,), dtype=np.float64),
            "valid_mask": np.empty((0,), dtype=bool),
            "valid_indices": np.empty((0,), dtype=np.int64),
        }
    if len(pts) != len(disp):
        raise ValueError(f"pts_l length {len(pts)} != disparities length {len(disp)}")

    tri_cfg = cfg.get("triangulation", cfg) if isinstance(cfg, Mapping) else {}
    min_disp = float(tri_cfg.get("min_disparity", 1.0))
    min_depth = float(tri_cfg.get("min_depth", 0.5))
    max_depth = float(tri_cfg.get("max_depth", 80.0))

    # Avoid division by zero before filtering
    safe_disp = np.where(disp >= min_disp, disp, np.nan)
    depths = (calib.f * calib.baseline) / safe_disp

    valid_mask = (
        (disp >= min_disp)
        & np.isfinite(depths)
        & (depths > min_depth)
        & (depths <= max_depth)
    )
    valid_indices = np.where(valid_mask)[0].astype(np.int64)
    if len(valid_indices) == 0:
        return {
            "pts_3d": np.empty((0, 3), dtype=np.float64),
            "pts_2d_l": np.empty((0, 2), dtype=np.float64),
            "depths": np.empty((0,), dtype=np.float64),
            "valid_mask": valid_mask,
            "valid_indices": valid_indices,
        }

    pts_valid = pts[valid_indices]
    z_valid = depths[valid_indices].astype(np.float64)

    # FR-18 Hook: apply object-size depth prior regularization when enabled
    if depth_prior_fn is not None and semantic_bboxes is not None:
        z_valid = np.asarray(
            depth_prior_fn(z_valid, pts_valid, semantic_bboxes, calib, cfg),
            dtype=np.float64,
        )
        z_valid = np.clip(z_valid, min_depth, max_depth)

    u_l = pts_valid[:, 0]
    v_l = pts_valid[:, 1]
    x_3d = (u_l - calib.cx) * z_valid / calib.f
    y_3d = (v_l - calib.fy * 0.0 - calib.cy) * z_valid / calib.fy
    pts_3d = np.column_stack((x_3d, y_3d, z_valid))

    return {
        "pts_3d": pts_3d,
        "pts_2d_l": pts_valid,
        "depths": z_valid,
        "valid_mask": valid_mask,
        "valid_indices": valid_indices,
    }

