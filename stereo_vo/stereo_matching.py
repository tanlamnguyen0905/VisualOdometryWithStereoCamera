"""Rectified left-right stereo matching with epipolar, disparity, and dynamic mask constraints.

Implements FR-6 (docs/PROJECT_DEFINITION.md §4.1 & §5.1).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def match_stereo(
    kpts_l: np.ndarray,
    desc_l: np.ndarray,
    kpts_r: np.ndarray,
    desc_r: np.ndarray,
    cfg: Mapping[str, Any],
    P_dyn_l: Optional[np.ndarray] = None,
    p_dyn_thresh: float = 0.85,
) -> dict[str, np.ndarray]:
    """Match left and right stereo keypoints under rectified epipolar and disparity gates (FR-6).

    Enforces:
        1. Lowe's descriptor ratio test (`matcher.ratio`, default `0.75`).
        2. Rectified horizontal epipolar constraint `|v_L - v_R| <= max_epipolar_diff` (default `2.0 px`).
        3. Positive disparity constraint `min_disparity <= u_L - u_R <= max_disparity`.
        4. Optional dynamic probability gate (`P_dyn_l(u_L, v_L) <= p_dyn_thresh`).

    Args:
        kpts_l: Left keypoint coordinates `(N_L, 2)` as `(u, v)`.
        desc_l: Left descriptors `(N_L, D)`.
        kpts_r: Right keypoint coordinates `(N_R, 2)` as `(u, v)`.
        desc_r: Right descriptors `(N_R, D)`.
        cfg: Full YAML configuration dict or `matcher` / `triangulation` sub-dicts.
        P_dyn_l: Optional `(H, W)` dynamic probability map on the left image.
        p_dyn_thresh: Maximum allowed `P_dyn_l` at left keypoint (`default = 0.85`).

    Returns:
        Dictionary with keys:
            - `idx_l`: 1-D int64 array of matched indices in `kpts_l`
            - `idx_r`: 1-D int64 array of matched indices in `kpts_r`
            - `pts_l`: `(M, 2)` float64 matched left coordinates
            - `pts_r`: `(M, 2)` float64 matched right coordinates
            - `disparities`: `(M,)` float64 stereo disparities `d = u_L - u_R`
    """
    pts_l = np.asarray(kpts_l, dtype=np.float64)
    pts_r = np.asarray(kpts_r, dtype=np.float64)
    empty_result = {
        "idx_l": np.empty((0,), dtype=np.int64),
        "idx_r": np.empty((0,), dtype=np.int64),
        "pts_l": np.empty((0, 2), dtype=np.float64),
        "pts_r": np.empty((0, 2), dtype=np.float64),
        "disparities": np.empty((0,), dtype=np.float64),
    }
    if len(pts_l) == 0 or len(pts_r) < 2 or desc_l is None or desc_r is None:
        return empty_result

    matcher_cfg = cfg.get("matcher", cfg) if isinstance(cfg, Mapping) else {}
    tri_cfg = cfg.get("triangulation", {}) if isinstance(cfg, Mapping) else {}

    ratio_thresh = float(matcher_cfg.get("ratio", 0.75))
    max_epi_diff = float(matcher_cfg.get("max_epipolar_diff", 2.0))
    min_disp = float(tri_cfg.get("min_disparity", 1.0))
    max_disp = float(tri_cfg.get("max_disparity", 320.0))

    # Optional pre-filter on left keypoints with high P_dyn
    valid_l_mask = np.ones(len(pts_l), dtype=bool)
    if P_dyn_l is not None:
        h, w = P_dyn_l.shape[:2]
        u_idx = np.clip(np.round(pts_l[:, 0]).astype(np.int64), 0, w - 1)
        v_idx = np.clip(np.round(pts_l[:, 1]).astype(np.int64), 0, h - 1)
        valid_l_mask = P_dyn_l[v_idx, u_idx] <= p_dyn_thresh

    is_binary = desc_l.dtype == np.uint8
    if cv2 is not None:
        norm_type = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
        bf = cv2.BFMatcher(norm_type, crossCheck=False)
        candidates: list[tuple[int, int, float]] = []

        if len(pts_l) >= 200 and len(pts_r) >= 200:
            # Rectified epipolar strip bucketing: only match within |v_L - v_R| <= max_epi_diff
            v_l_all = pts_l[:, 1]
            v_r_all = pts_r[:, 1]
            order_r = np.argsort(v_r_all)
            v_r_sorted = v_r_all[order_r]
            desc_r_sorted = desc_r[order_r]

            v_min = float(v_l_all.min())
            v_max = float(v_l_all.max())
            strip_h = max(16.0, max_epi_diff * 8.0)
            n_strips = max(1, int(np.ceil((v_max - v_min + 1.0) / strip_h)))

            valid_l_indices = np.where(valid_l_mask)[0]
            if len(valid_l_indices) > 0:
                strip_ids = np.clip(
                    ((v_l_all[valid_l_indices] - v_min) / strip_h).astype(np.int64),
                    0,
                    n_strips - 1,
                )
                order_l = np.argsort(strip_ids)
                sorted_l_idx = valid_l_indices[order_l]
                sorted_strips = strip_ids[order_l]
                boundaries = np.searchsorted(sorted_strips, np.arange(n_strips + 1))

                for s in range(n_strips):
                    b0, b1 = int(boundaries[s]), int(boundaries[s + 1])
                    if b0 >= b1:
                        continue
                    l_idx_s = sorted_l_idx[b0:b1]
                    y_lo = v_min + s * strip_h - max_epi_diff
                    y_hi = v_min + (s + 1) * strip_h + max_epi_diff
                    r0 = int(np.searchsorted(v_r_sorted, y_lo, side="left"))
                    r1 = int(np.searchsorted(v_r_sorted, y_hi, side="right"))
                    if r1 - r0 < 2:
                        continue
                    knn_s = bf.knnMatch(desc_l[l_idx_s], desc_r_sorted[r0:r1], k=2)
                    r_map = order_r[r0:r1]
                    for pair in knn_s:
                        if len(pair) < 2:
                            continue
                        m, n = pair[0], pair[1]
                        if m.distance < ratio_thresh * max(n.distance, 1e-6):
                            candidates.append(
                                (int(l_idx_s[m.queryIdx]), int(r_map[m.trainIdx]), float(m.distance))
                            )
        else:
            knn_matches = bf.knnMatch(desc_l, desc_r, k=2)
            for pair in knn_matches:
                if len(pair) < 2:
                    continue
                m, n = pair[0], pair[1]
                if not valid_l_mask[m.queryIdx]:
                    continue
                if m.distance < ratio_thresh * max(n.distance, 1e-6):
                    candidates.append((int(m.queryIdx), int(m.trainIdx), float(m.distance)))
    else:
        # Pure NumPy fallback when cv2 is unavailable
        dl = desc_l.astype(np.float32)
        dr = desc_r.astype(np.float32)
        dists = np.linalg.norm(dl[:, None, :] - dr[None, :, :], axis=2)
        part = np.argpartition(dists, kth=1, axis=1)[:, :2]
        candidates = []
        for i in range(len(pts_l)):
            if not valid_l_mask[i]:
                continue
            j0, j1 = int(part[i, 0]), int(part[i, 1])
            d0, d1 = float(dists[i, j0]), float(dists[i, j1])
            if d0 > d1:
                j0, j1, d0, d1 = j1, j0, d1, d0
            if d0 < ratio_thresh * max(d1, 1e-6):
                candidates.append((i, j0, d0))

    # Filter by rectified epipolar line (|v_L - v_R| <= max_epi_diff) and disparity (min_disp <= d <= max_disp)
    # Keep best (smallest descriptor distance) per right keypoint to enforce 1-to-1 matching
    best_for_right: dict[int, tuple[int, float, float]] = {}
    for idx_l, idx_r, dist in candidates:
        u_l, v_l = pts_l[idx_l]
        u_r, v_r = pts_r[idx_r]
        if abs(v_l - v_r) > max_epi_diff:
            continue
        disp = float(u_l - u_r)
        if disp < min_disp or disp > max_disp:
            continue
        prev = best_for_right.get(idx_r)
        if prev is None or dist < prev[1]:
            best_for_right[idx_r] = (idx_l, dist, disp)

    if not best_for_right:
        return empty_result

    # Sort by idx_l for deterministic ordering
    matched = sorted(
        [(idx_l, idx_r, disp) for idx_r, (idx_l, _, disp) in best_for_right.items()],
        key=lambda x: x[0],
    )
    idx_l_arr = np.array([m[0] for m in matched], dtype=np.int64)
    idx_r_arr = np.array([m[1] for m in matched], dtype=np.int64)
    disp_arr = np.array([m[2] for m in matched], dtype=np.float64)

    return {
        "idx_l": idx_l_arr,
        "idx_r": idx_r_arr,
        "pts_l": pts_l[idx_l_arr],
        "pts_r": pts_r[idx_r_arr],
        "disparities": disp_arr,
    }
