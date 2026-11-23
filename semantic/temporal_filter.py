"""3-Frame Temporal Consistency Check separating parked vs. moving dynamic instances.

Implements FR-14 (Direction #1 in docs/PROJECT_DEFINITION.md §4.3-1 & §5.1) and IR-4:
    `temporal_filter.filter_dynamic(M, residuals, cfg) -> is_moving`

Core idea:
    Semantic segmentation provides a *class prior* (`M(x, y) == 1` for `{car, person, ...}`),
    while multi-view geometry provides the *motion state* via 3-frame reprojection residuals:
        `e_i = || pi(T_{t <- t-2} * X_{t-2, i}) - x_{t, i} ||_2`
    - If `e_i > tau_motion` -> **Moving** (dynamic outlier / motion-compensation candidate).
    - If `e_i <= tau_motion` -> **Static** (e.g., parked car retained 100% as static landmark).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from semantic.dynamic_mask import _dilate, sample_at
from semantic.segmentation import _semantic_cfg


def compute_reprojection_residuals(
    pts3d_ref: np.ndarray,
    pts2d_curr: np.ndarray,
    T_curr_from_ref: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Compute Euclidean pixel reprojection residuals `||pi(T * X_ref) - x_curr||_2` (FR-14).

    Args:
        pts3d_ref: `(N, 3)` 3D landmarks expressed in the reference camera frame (typically `t-2`,
            or `t-1` when a track has not yet spanned 3 frames).
        pts2d_curr: `(N, 2)` observed 2D pixel coordinates `(u, v)` in the current frame `t`.
        T_curr_from_ref: `(4, 4)` `SE(3)` transform mapping reference camera coordinates to current
            camera coordinates (`X_curr = R @ X_ref + t`), i.e. `T_global(t)^-1 @ T_global(ref)`.
        K: `(3, 3)` camera intrinsic matrix.

    Returns:
        `(N,)` float64 array of pixel reprojection errors (`inf` for points with `Z <= 1e-6`).
    """
    p3d = np.asarray(pts3d_ref, dtype=np.float64).reshape(-1, 3)
    p2d = np.asarray(pts2d_curr, dtype=np.float64).reshape(-1, 2)
    n = len(p3d)
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    if len(p2d) != n:
        raise ValueError(f"pts3d_ref length {n} != pts2d_curr length {len(p2d)}")

    T = np.asarray(T_curr_from_ref, dtype=np.float64)
    K_mat = np.asarray(K, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]

    x_curr = (p3d @ R.T) + t.reshape(1, 3)
    z = x_curr[:, 2]
    valid_z = z > 1e-6

    residuals = np.full(n, np.inf, dtype=np.float64)
    if np.any(valid_z):
        uv_h = (x_curr[valid_z] @ K_mat.T)
        uv = uv_h[:, :2] / uv_h[:, 2:3]
        residuals[valid_z] = np.linalg.norm(uv - p2d[valid_z], axis=1)

    return residuals


def filter_dynamic(
    M: np.ndarray,
    residuals: np.ndarray,
    cfg: Mapping[str, Any],
    pts2d: Optional[np.ndarray] = None,
    instance_ids: Optional[np.ndarray] = None,
    min_instance_votes: int = 2,
) -> np.ndarray:
    """Classify potentially dynamic pixels or keypoints into *Moving* vs. *Static* (FR-14, IR-4).

    Supports both 2-D pixel-grid inputs and 1-D keypoint inputs:
    1. **Pixel-grid mode** (`pts2d is None` and `residuals.shape == M.shape`):
       Returns `(H, W)` bool mask where `is_moving[y, x] = M[y, x] & (residuals[y, x] > tau_motion)`.
       If `instance_ids` `(H, W)` is also given, each instance is decided by the median residual of
       its finite-residual pixels so an entire moving rigid object is classified coherently.
    2. **Keypoint mode** (`pts2d` of shape `(N, 2)` and `residuals` of shape `(N,)`):
       Returns `(N,)` bool array where `is_moving[i]` is True iff keypoint `i` lies inside `M` and
       its motion state exceeds `tau_motion`. When `instance_ids` `(H, W)` is supplied, keypoints
       belonging to the same segmented instance (`inst_id > 0`) are judged by the instance's median
       finite residual whenever at least `min_instance_votes` keypoints fall on that instance.

    Args:
        M: `(H, W)` bool/uint8 dynamic class mask (`1` for potentially dynamic classes).
        residuals: Either `(H, W)` per-pixel residual map or `(N,)` per-keypoint residual array.
        cfg: Full YAML config or `semantic` sub-dict containing `tau_motion` (`default = 2.5` px)
            and `mode`.
        pts2d: Optional `(N, 2)` keypoint coordinates `(u, v)` for 1-D keypoint mode.
        instance_ids: Optional `(H, W)` int32 instance ID map (`0` = background, `1..K` = instances)
            enabling coherent per-instance median voting.
        min_instance_votes: Minimum finite keypoints on an instance before using instance median
            voting (`default = 2`).

    Returns:
        Boolean array `is_moving` of shape `(H, W)` (pixel-grid mode) or `(N,)` (keypoint mode).
    """
    sem = _semantic_cfg(cfg)
    mode = str(sem.get("mode", "hard_temporal")).lower().strip()
    tau_motion = float(sem.get("tau_motion", 2.5))

    M_bool = np.asarray(M, dtype=bool)
    res_arr = np.asarray(residuals, dtype=np.float64)

    # Mode 1: 2-D pixel-grid residuals (exact IR-4 shape parity with M)
    if pts2d is None and res_arr.ndim == 2:
        if res_arr.shape != M_bool.shape:
            raise ValueError(f"M shape {M_bool.shape} != residuals shape {res_arr.shape}")
        if mode == "mask_only" or tau_motion <= 0.0:
            return M_bool.copy()

        moving = M_bool & np.isfinite(res_arr) & (res_arr > tau_motion)
        if instance_ids is not None:
            inst = np.asarray(instance_ids)
            if inst.shape == M_bool.shape:
                out = np.zeros_like(M_bool, dtype=bool)
                for iid in np.unique(inst[M_bool]):
                    if iid <= 0:
                        continue
                    sel = M_bool & (inst == iid)
                    valid_r = res_arr[sel]
                    valid_r = valid_r[np.isfinite(valid_r)]
                    if len(valid_r) >= min_instance_votes:
                        if float(np.median(valid_r)) > tau_motion:
                            out[sel] = True
                    else:
                        out[sel] = moving[sel]
                # Preserve any dynamic pixels outside labeled instances (e.g. dilated border)
                uninst = M_bool & (inst <= 0)
                out[uninst] = moving[uninst]
                return out
        return moving

    # Mode 2: 1-D per-keypoint residuals
    if pts2d is None:
        # Allow calling filter_dynamic(M_1d, residuals_1d, cfg) directly on pre-sampled 1-D M
        if M_bool.ndim == 1 and res_arr.ndim == 1 and len(M_bool) == len(res_arr):
            if mode == "mask_only" or tau_motion <= 0.0:
                return M_bool.copy()
            return M_bool & np.isfinite(res_arr) & (res_arr > tau_motion)
        raise ValueError("Provide pts2d when residuals is 1-D and M is 2-D.")

    pts = np.asarray(pts2d, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if len(res_arr) != n:
        raise ValueError(f"pts2d length {n} != residuals length {len(res_arr)}")
    if n == 0:
        return np.empty((0,), dtype=bool)

    on_dynamic = sample_at(M_bool, pts, fill_value=False).astype(bool)
    if mode == "mask_only" or tau_motion <= 0.0:
        return on_dynamic

    finite_r = np.isfinite(res_arr)
    is_moving = on_dynamic & finite_r & (res_arr > tau_motion)

    if instance_ids is not None:
        inst_map = np.asarray(instance_ids)
        if inst_map.shape == M_bool.shape:
            kp_inst = sample_at(inst_map, pts, fill_value=0)
            unique_ids = np.unique(kp_inst[on_dynamic & (kp_inst > 0)])
            for iid in unique_ids:
                sel = on_dynamic & (kp_inst == iid)
                valid_vals = res_arr[sel & finite_r]
                if len(valid_vals) >= min_instance_votes:
                    inst_is_moving = float(np.median(valid_vals)) > tau_motion
                    is_moving[sel] = inst_is_moving

    return is_moving


def build_motion_masks(
    M: np.ndarray,
    pts2d: np.ndarray,
    is_moving_kpts: np.ndarray,
    instance_ids: Optional[np.ndarray] = None,
    dilation: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(M_moving, M_parked)` pixel-level masks for diagnostics & visualization (FR-14, FR-26).

    Args:
        M: `(H, W)` bool dynamic class mask.
        pts2d: `(N, 2)` tracked keypoint coordinates.
        is_moving_kpts: `(N,)` bool array from `filter_dynamic`.
        instance_ids: Optional `(H, W)` int32 instance ID map (`1..K`).
        dilation: Optional dilation radius `r` in px applied to `M_moving`.

    Returns:
        Tuple `(M_moving, M_parked)` of `(H, W)` boolean masks partitioning `M`.
    """
    M_bool = np.asarray(M, dtype=bool)
    h, w = M_bool.shape[:2]
    M_moving = np.zeros((h, w), dtype=bool)

    pts = np.asarray(pts2d, dtype=np.float64).reshape(-1, 2)
    mov = np.asarray(is_moving_kpts, dtype=bool).reshape(-1)

    if len(pts) > 0 and np.any(mov):
        if instance_ids is not None and np.asarray(instance_ids).shape == (h, w):
            inst_map = np.asarray(instance_ids)
            kp_inst = sample_at(inst_map, pts, fill_value=0)
            moving_inst_ids = np.unique(kp_inst[mov & (kp_inst > 0)])
            if len(moving_inst_ids) > 0:
                M_moving = M_bool & np.isin(inst_map, moving_inst_ids)
        else:
            # Without instance IDs, mark small patches around moving keypoints inside M
            mov_pts = pts[mov]
            u = np.clip(np.round(mov_pts[:, 0]).astype(np.int64), 0, w - 1)
            v = np.clip(np.round(mov_pts[:, 1]).astype(np.int64), 0, h - 1)
            M_moving[v, u] = True
            M_moving &= M_bool

    if dilation > 0 and np.any(M_moving):
        M_moving = _dilate(M_moving.astype(np.uint8), int(dilation)).astype(bool)

    M_parked = M_bool & (~M_moving)
    return M_moving, M_parked
