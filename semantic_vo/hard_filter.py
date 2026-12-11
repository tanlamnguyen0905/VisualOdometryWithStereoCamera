"""Selective and mask-only hard feature filtering for Dynamic Stereo VO.

Modes (`semantic.mode` in YAML):
    - `mask_only` (`M2-mask`, DS-SLAM / DynaSLAM replay): drops EVERY keypoint where `M(x, y) == 1`.
    - `hard_temporal` (`M2`, Selective Temporal-Aware): drops a keypoint **iff** `M(x, y) == 1`
      AND `is_moving == True`, retaining 100% of static parked-car keypoints.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from semantic.dynamic_mask import dilate_mask, sample_at
from semantic.segmentation import get_semantic_cfg


def _extract_xy(kpts: np.ndarray | Sequence[Any]) -> np.ndarray:
    """Extract `(N, 2)` float64 `(u, v)` coordinates from a numpy array or OpenCV KeyPoint sequence."""
    if isinstance(kpts, np.ndarray):
        return np.asarray(kpts, dtype=np.float64).reshape(-1, 2)
    if len(kpts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    first = kpts[0]
    if hasattr(first, "pt"):
        return np.asarray([kp.pt for kp in kpts], dtype=np.float64).reshape(-1, 2)
    return np.asarray(kpts, dtype=np.float64).reshape(-1, 2)


def compute_keep_mask(
    kpts: np.ndarray | Sequence[Any],
    M: np.ndarray,
    is_moving: Optional[np.ndarray],
    cfg: Mapping[str, Any],
    apply_dilation: bool = True,
) -> np.ndarray:
    """Compute boolean `keep_mask` of keypoints retained after hard dynamic filtering.

    Args:
        kpts: `(N, 2)` array of `(u, v)` pixel coordinates or sequence of `cv2.KeyPoint`.
        M: `(H, W)` bool/uint8 dynamic class mask (`1` on dynamic classes `D`).
        is_moving: Motion state from `temporal_filter.filter_dynamic` — either a `(H, W)` bool
            pixel mask, a `(N,)` bool per-keypoint array, or `None` (treated as all-moving in
            `mask_only` mode and all-static in `hard_temporal` mode).
        cfg: Full YAML config or `semantic` sub-dict using `mode` (`"hard_temporal"` | `"mask_only"`)
            and `dilation` radius `r` in pixels (`default = 0`).
        apply_dilation: Whether to dilate the drop mask by `semantic.dilation` (`default = True`).
            Set to `False` if `M` / `is_moving` was already dilated upstream to avoid double-dilation.

    Returns:
        `(N,)` boolean array where `True` = keep keypoint and `False` = drop keypoint.
    """
    pts = _extract_xy(kpts)
    n = len(pts)
    if n == 0:
        return np.empty((0,), dtype=bool)

    sem = get_semantic_cfg(cfg)
    mode = str(sem.get("mode", "hard_temporal")).lower().strip()
    radius = int(sem.get("dilation", 0) or 0) if apply_dilation else 0
    moving_dilation = max(0, int(sem.get("moving_dilation", 0) or 0))

    M_bool = np.asarray(M, dtype=bool)
    h, w = M_bool.shape[:2]

    # Mode A: Blind mask-only removal (M2-mask, DS-SLAM / DynaSLAM style)
    if mode == "mask_only":
        drop_region = dilate_mask(M_bool.astype(np.uint8), radius).astype(bool) if radius > 0 else M_bool
        on_drop = sample_at(drop_region, pts, fill_value=False).astype(bool)
        return ~on_drop

    # Mode B: Selective temporal-aware removal (M2 — keeps parked cars 100%)
    if is_moving is None:
        return np.ones(n, dtype=bool)

    mov_arr = np.asarray(is_moving, dtype=bool)

    # Case 1: 2-D pixel-level moving mask `(H, W)`
    if mov_arr.ndim == 2 and mov_arr.shape == (h, w):
        drop_region = mov_arr if moving_dilation > 0 else (M_bool & mov_arr)
        if radius > 0 and np.any(drop_region):
            drop_region = dilate_mask(drop_region.astype(np.uint8), radius).astype(bool)
        on_drop = sample_at(drop_region, pts, fill_value=False).astype(bool)
        return ~on_drop

    # Case 2: 1-D per-keypoint moving flags `(N,)`
    if mov_arr.ndim == 1 and len(mov_arr) == n:
        if moving_dilation > 0:
            drop_kpts = mov_arr.copy()
        else:
            on_M = sample_at(M_bool, pts, fill_value=False).astype(bool)
            drop_kpts = on_M & mov_arr
        if radius > 0 and np.any(drop_kpts):
            # Remove immediate pixel neighbours within radius `r` of moving keypoints
            mov_pts = pts[drop_kpts]
            diff = pts[:, None, :] - mov_pts[None, :, :]
            dists_sq = np.sum(diff * diff, axis=2)
            near_moving = np.any(dists_sq <= float(radius * radius), axis=1)
            drop_kpts = drop_kpts | near_moving
        return ~drop_kpts

    raise ValueError(
        f"is_moving shape {mov_arr.shape} must match either M shape {(h, w)} or keypoint count ({n},)"
    )


def apply(
    kpts: np.ndarray | Sequence[Any],
    M: np.ndarray,
    is_moving: Optional[np.ndarray],
    cfg: Mapping[str, Any],
    return_mask: bool = False,
    apply_dilation: bool = True,
) -> np.ndarray | list[Any] | Tuple[np.ndarray | list[Any], np.ndarray]:
    """Filter keypoints using selective (`M2`) or blind (`M2-mask`) hard filtering.

    Args:
        kpts: `(N, 2)` numpy array or sequence of `cv2.KeyPoint`.
        M: `(H, W)` bool/uint8 dynamic class mask.
        is_moving: `(H, W)` or `(N,)` bool motion mask from `temporal_filter.filter_dynamic`.
        cfg: Full YAML config or `semantic` sub-dict.
        return_mask: If `True`, return `(kpts_filtered, keep_mask)`; otherwise return `kpts_filtered`.
        apply_dilation: Whether to apply `semantic.dilation` radius `r` (`default = True`).

    Returns:
        Filtered keypoints (matching input container type) or `(kpts_filtered, keep_mask)`.
    """
    keep_mask = compute_keep_mask(kpts, M, is_moving, cfg, apply_dilation=apply_dilation)
    if isinstance(kpts, np.ndarray):
        filtered: np.ndarray | list[Any] = kpts[keep_mask]
    else:
        filtered = [kp for kp, keep in zip(kpts, keep_mask) if keep]

    if return_mask:
        return filtered, keep_mask
    return filtered
