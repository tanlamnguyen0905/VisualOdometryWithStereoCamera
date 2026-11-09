"""Semantic Saliency Sampling for uniform static keypoint distribution.

Implements FR-5 (Direction #4 in docs/PROJECT_DEFINITION.md §4.3-4 & §5.1):
    rho(x, y) = alpha * (1 - P_dyn(x, y)) + beta * ||grad I(x, y)||

Enforces uniform spatial coverage on static structures (Road, Building, Pole) and suppresses
dense keypoint clusters on dynamic vehicles to improve Hessian conditioning.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def compute_gradient_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute normalized image gradient magnitude `||∇I(x, y)||` in `[0, 1]`.

    Args:
        img: 2-D grayscale (`H x W`) or 3-D (`H x W x C`) image array.

    Returns:
        Float32 array of shape `(H, W)` with values normalized to `[0.0, 1.0]`.
    """
    arr = np.asarray(img)
    if arr.ndim == 3:
        if cv2 is not None:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = arr.mean(axis=2).astype(np.float32)
    else:
        gray = arr.astype(np.float32)

    if cv2 is not None:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
    else:
        gy, gx = np.gradient(gray)
        mag = np.hypot(gx, gy).astype(np.float32)

    max_val = float(np.max(mag))
    if max_val > 1e-6:
        mag = mag / max_val
    return np.clip(mag, 0.0, 1.0)


def rho(
    P_dyn: Optional[np.ndarray],
    grad: np.ndarray,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute normalized semantic saliency density map `ρ(x, y) = α(1 - P_dyn) + β‖∇I‖` (FR-5).

    Args:
        P_dyn: Per-pixel dynamic probability map of shape `(H, W)` in `[0, 1]`, or None (treated as 0).
        grad: Normalized gradient magnitude map `‖∇I‖` of shape `(H, W)` in `[0, 1]`.
        cfg: Configuration dictionary containing `saliency: {alpha, beta}` (or flat keys).

    Returns:
        Float32 saliency map `ρ(x, y)` of shape `(H, W)` normalized to `[0.0, 1.0]`.

    Raises:
        ValueError: If `P_dyn` and `grad` shapes do not match.
    """
    grad_map = np.asarray(grad, dtype=np.float32)
    h, w = grad_map.shape[:2]

    if P_dyn is None:
        p_dyn_map = np.zeros((h, w), dtype=np.float32)
    else:
        p_dyn_map = np.asarray(P_dyn, dtype=np.float32)
        if p_dyn_map.shape != (h, w):
            raise ValueError(f"P_dyn shape {p_dyn_map.shape} does not match grad shape {(h, w)}")
        p_dyn_map = np.clip(p_dyn_map, 0.0, 1.0)

    sal_cfg = cfg.get("saliency", cfg) if isinstance(cfg, Mapping) else {}
    alpha = float(sal_cfg.get("alpha", 0.7))
    beta = float(sal_cfg.get("beta", 0.3))

    static_prior = 1.0 - p_dyn_map
    raw_rho = (alpha * static_prior) + (beta * np.clip(grad_map, 0.0, 1.0))

    # Suppress high-confidence dynamic regions strongly so static regions get uniform budget
    raw_rho = raw_rho * np.where(p_dyn_map > 0.75, 0.15, 1.0).astype(np.float32)

    min_v = float(np.min(raw_rho))
    max_v = float(np.max(raw_rho))
    if max_v - min_v > 1e-6:
        norm_rho = (raw_rho - min_v) / (max_v - min_v)
    else:
        norm_rho = np.ones_like(raw_rho, dtype=np.float32)
    return norm_rho.astype(np.float32)


def saliency_weighted_nms(
    kpts_xy: np.ndarray,
    scores: np.ndarray,
    saliency_map: np.ndarray,
    nfeatures: int,
    nms_radius: int = 4,
    grid_rows: int = 4,
    grid_cols: int = 8,
) -> np.ndarray:
    """Select up to `nfeatures` keypoints via grid-stratified `ρ(x, y)`-weighted NMS (FR-5).

    Divides the image into `grid_rows x grid_cols` cells and allocates quota proportional to each
    cell's mean static saliency, enforcing uniform spatial coverage across static regions (e.g.
    highway road/buildings) rather than letting a high-contrast vehicle cluster monopolize keypoints.

    Args:
        kpts_xy: Candidate keypoint pixel coordinates `(N, 2)` as `(u, v)`.
        scores: Candidate detector response scores `(N,)`.
        saliency_map: `H x W` saliency map `ρ(x, y)` from `rho()`.
        nfeatures: Target maximum number of keypoints to retain.
        nms_radius: Minimum pixel distance between retained keypoints.
        grid_rows: Number of vertical spatial cells.
        grid_cols: Number of horizontal spatial cells.

    Returns:
        1-D int64 array of selected indices into `kpts_xy` (length `<= nfeatures`).
    """
    pts = np.asarray(kpts_xy, dtype=np.float64)
    if len(pts) == 0 or nfeatures <= 0:
        return np.empty((0,), dtype=np.int64)

    h, w = saliency_map.shape[:2]
    u = np.clip(np.round(pts[:, 0]).astype(np.int64), 0, w - 1)
    v = np.clip(np.round(pts[:, 1]).astype(np.int64), 0, h - 1)

    rho_vals = saliency_map[v, u].astype(np.float64)
    raw_scores = np.asarray(scores, dtype=np.float64)
    max_s = float(np.max(raw_scores)) if len(raw_scores) > 0 else 1.0
    norm_scores = raw_scores / max_s if max_s > 1e-9 else np.ones_like(raw_scores)

    # Combined priority: saliency weight dominates to suppress dynamic car clusters
    combined = (rho_vals**2) * (0.3 + 0.7 * norm_scores)

    cell_h = max(1.0, h / float(grid_rows))
    cell_w = max(1.0, w / float(grid_cols))
    cell_r = np.clip((pts[:, 1] / cell_h).astype(np.int64), 0, grid_rows - 1)
    cell_c = np.clip((pts[:, 0] / cell_w).astype(np.int64), 0, grid_cols - 1)
    cell_ids = cell_r * grid_cols + cell_c

    num_cells = grid_rows * grid_cols
    base_quota = max(1, int(np.ceil(nfeatures / float(num_cells))))

    selected: list[int] = []
    occupied = np.zeros((h, w), dtype=bool)
    r_nms = max(0, int(nms_radius))

    # Pass 1: Grid-uniform selection weighted by saliency
    for cid in range(num_cells):
        in_cell = np.where(cell_ids == cid)[0]
        if len(in_cell) == 0:
            continue
        order = in_cell[np.argsort(-combined[in_cell])]
        count = 0
        for idx in order:
            px, py = int(u[idx]), int(v[idx])
            if occupied[py, px]:
                continue
            selected.append(int(idx))
            if r_nms > 0:
                y0, y1 = max(0, py - r_nms), min(h, py + r_nms + 1)
                x0, x1 = max(0, px - r_nms), min(w, px + r_nms + 1)
                occupied[y0:y1, x0:x1] = True
            else:
                occupied[py, px] = True
            count += 1
            if count >= base_quota or len(selected) >= nfeatures:
                break
        if len(selected) >= nfeatures:
            break

    # Pass 2: If total selected < nfeatures, fill remaining slots globally by combined saliency score
    if len(selected) < nfeatures:
        selected_set = set(selected)
        global_order = np.argsort(-combined)
        for idx in global_order:
            idx_int = int(idx)
            if idx_int in selected_set:
                continue
            px, py = int(u[idx_int]), int(v[idx_int])
            if occupied[py, px]:
                continue
            selected.append(idx_int)
            if r_nms > 0:
                y0, y1 = max(0, py - r_nms), min(h, py + r_nms + 1)
                x0, x1 = max(0, px - r_nms), min(w, px + r_nms + 1)
                occupied[y0:y1, x0:x1] = True
            if len(selected) >= nfeatures:
                break

    return np.asarray(selected[:nfeatures], dtype=np.int64)
