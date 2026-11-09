"""Frame-to-frame temporal feature matching with optical-flow and dynamic velocity gating.

Implements FR-8 (docs/PROJECT_DEFINITION.md §4.1 & §5.1).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def match_temporal(
    pts3d_prev: np.ndarray,
    kpts_prev: np.ndarray,
    desc_prev: np.ndarray,
    kpts_curr: np.ndarray,
    desc_curr: np.ndarray,
    cfg: Mapping[str, Any],
    P_dyn_prev: Optional[np.ndarray] = None,
    P_dyn_curr: Optional[np.ndarray] = None,
    max_flow_px: float = 150.0,
) -> dict[str, np.ndarray]:
    """Match triangulated landmarks from frame `t-1` to 2D keypoints in frame `t` (FR-8).

    Enforces:
        1. Lowe's descriptor ratio test (`matcher.ratio`, default `0.75`).
        2. Maximum 2D optical-flow displacement `||x_curr - x_prev|| <= max_flow_px`.
        3. Dynamic velocity gate (`FR-8`): if `P_dyn_prev` / `P_dyn_curr` are provided, rejects
           matches on high-`P_dyn` regions whose 2-frame optical flow deviates strongly from the
           median static scene flow.

    Args:
        pts3d_prev: `(M_prev, 3)` 3D landmarks in frame `t-1` camera coordinates.
        kpts_prev: `(M_prev, 2)` 2D keypoint coordinates in frame `t-1` corresponding to `pts3d_prev`.
        desc_prev: `(M_prev, D)` descriptors of the triangulated keypoints in frame `t-1`.
        kpts_curr: `(K_curr, 2)` 2D keypoint coordinates in frame `t`.
        desc_curr: `(K_curr, D)` descriptors in frame `t`.
        cfg: Full YAML configuration dict or `matcher` sub-dict.
        P_dyn_prev: Optional `(H, W)` dynamic probability map at `t-1`.
        P_dyn_curr: Optional `(H, W)` dynamic probability map at `t`.
        max_flow_px: Maximum allowed pixel displacement between consecutive frames.

    Returns:
        Dictionary containing:
            - `idx_prev`: 1-D int64 indices into `pts3d_prev` / `kpts_prev`
            - `idx_curr`: 1-D int64 indices into `kpts_curr`
            - `pts_3d`: `(C, 3)` float64 matched 3D landmarks from `t-1`
            - `pts_2d_prev`: `(C, 2)` float64 matched 2D coordinates in `t-1`
            - `pts_2d_curr`: `(C, 2)` float64 matched 2D coordinates in `t`
            - `flows`: `(C, 2)` float64 optical flow vectors `x_curr - x_prev`
    """
    p3d = np.asarray(pts3d_prev, dtype=np.float64)
    kp_prev = np.asarray(kpts_prev, dtype=np.float64)
    kp_curr = np.asarray(kpts_curr, dtype=np.float64)
    empty = {
        "idx_prev": np.empty((0,), dtype=np.int64),
        "idx_curr": np.empty((0,), dtype=np.int64),
        "pts_3d": np.empty((0, 3), dtype=np.float64),
        "pts_2d_prev": np.empty((0, 2), dtype=np.float64),
        "pts_2d_curr": np.empty((0, 2), dtype=np.float64),
        "flows": np.empty((0, 2), dtype=np.float64),
    }
    if len(p3d) == 0 or len(kp_curr) < 2 or desc_prev is None or desc_curr is None:
        return empty

    matcher_cfg = cfg.get("matcher", cfg) if isinstance(cfg, Mapping) else {}
    ratio_thresh = float(matcher_cfg.get("ratio", 0.75))

    is_binary = desc_prev.dtype == np.uint8
    if cv2 is not None:
        norm_type = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
        bf = cv2.BFMatcher(norm_type, crossCheck=False)
        knn_matches = bf.knnMatch(desc_prev, desc_curr, k=2)
        candidates: list[tuple[int, int, float]] = []
        for pair in knn_matches:
            if len(pair) < 2:
                continue
            m, n = pair[0], pair[1]
            if m.distance < ratio_thresh * max(n.distance, 1e-6):
                candidates.append((int(m.queryIdx), int(m.trainIdx), float(m.distance)))
    else:
        d_prev = desc_prev.astype(np.float32)
        d_curr = desc_curr.astype(np.float32)
        dists = np.linalg.norm(d_prev[:, None, :] - d_curr[None, :, :], axis=2)
        part = np.argpartition(dists, kth=1, axis=1)[:, :2]
        candidates = []
        for i in range(len(kp_prev)):
            j0, j1 = int(part[i, 0]), int(part[i, 1])
            d0, d1 = float(dists[i, j0]), float(dists[i, j1])
            if d0 > d1:
                j0, j1, d0, d1 = j1, j0, d1, d0
            if d0 < ratio_thresh * max(d1, 1e-6):
                candidates.append((i, j0, d0))

    # 1-to-1 deduplication and max optical-flow gating
    best_for_curr: dict[int, tuple[int, float]] = {}
    for idx_p, idx_c, dist in candidates:
        flow_vec = kp_curr[idx_c] - kp_prev[idx_p]
        if float(np.hypot(flow_vec[0], flow_vec[1])) > max_flow_px:
            continue
        prev = best_for_curr.get(idx_c)
        if prev is None or dist < prev[1]:
            best_for_curr[idx_c] = (idx_p, dist)

    if not best_for_curr:
        return empty

    matched = sorted(
        [(idx_p, idx_c) for idx_c, (idx_p, _) in best_for_curr.items()],
        key=lambda x: x[0],
    )
    idx_prev_arr = np.array([m[0] for m in matched], dtype=np.int64)
    idx_curr_arr = np.array([m[1] for m in matched], dtype=np.int64)

    pts_prev_m = kp_prev[idx_prev_arr]
    pts_curr_m = kp_curr[idx_curr_arr]
    flows = pts_curr_m - pts_prev_m

    # FR-8: 2-frame P_dyn-averaged velocity gate
    if (P_dyn_prev is not None or P_dyn_curr is not None) and len(flows) >= 8:
        h, w = (P_dyn_curr if P_dyn_curr is not None else P_dyn_prev).shape[:2]  # type: ignore[union-attr]
        p_sum = np.zeros(len(flows), dtype=np.float64)
        n_maps = 0
        if P_dyn_prev is not None:
            u_p = np.clip(np.round(pts_prev_m[:, 0]).astype(np.int64), 0, w - 1)
            v_p = np.clip(np.round(pts_prev_m[:, 1]).astype(np.int64), 0, h - 1)
            p_sum += P_dyn_prev[v_p, u_p]
            n_maps += 1
        if P_dyn_curr is not None:
            u_c = np.clip(np.round(pts_curr_m[:, 0]).astype(np.int64), 0, w - 1)
            v_c = np.clip(np.round(pts_curr_m[:, 1]).astype(np.int64), 0, h - 1)
            p_sum += P_dyn_curr[v_c, u_c]
            n_maps += 1
        p_avg = p_sum / float(max(1, n_maps))

        static_mask = p_avg < 0.3
        ref_flows = flows[static_mask] if np.sum(static_mask) >= 4 else flows
        median_flow = np.median(ref_flows, axis=0)
        flow_dev = np.linalg.norm(flows - median_flow, axis=1)
        mad = float(np.median(flow_dev)) + 1.5
        keep_gate = ~((p_avg > 0.5) & (flow_dev > 3.5 * mad))

        idx_prev_arr = idx_prev_arr[keep_gate]
        idx_curr_arr = idx_curr_arr[keep_gate]
        pts_prev_m = pts_prev_m[keep_gate]
        pts_curr_m = pts_curr_m[keep_gate]
        flows = flows[keep_gate]

    return {
        "idx_prev": idx_prev_arr,
        "idx_curr": idx_curr_arr,
        "pts_3d": p3d[idx_prev_arr],
        "pts_2d_prev": pts_prev_m,
        "pts_2d_curr": pts_curr_m,
        "flows": flows,
    }

