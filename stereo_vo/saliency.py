"""Semantic Saliency Sampling for uniform static keypoint distribution.

Implements:
    rho(x, y) = (alpha * (1 - P_dyn(x, y)) + beta * ||grad I(x, y)||) / (alpha + beta)
with smooth dynamic attenuation `(1 - 0.85 * P_dyn^2)` and saliency-proportional
grid-stratified Euclidean NMS to enforce uniform coverage on static structures
while suppressing dense keypoint clusters on dynamic vehicles.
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
        mag = cv2.magnitude(gx, gy)
    else:
        gy, gx = np.gradient(gray)
        mag = np.hypot(gx, gy).astype(np.float32)

    max_val = float(mag.max()) if mag.size else 0.0
    if max_val > 1e-6:
        mag *= np.float32(1.0 / max_val)
    np.clip(mag, 0.0, 1.0, out=mag)
    return mag


def rho(
    P_dyn: Optional[np.ndarray],
    grad: np.ndarray,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute semantic saliency density map `ρ(x, y) ∈ [0, 1]`.

    Normalizes by `alpha + beta` (instead of per-frame min-max stretching) so static
    regions retain their `alpha / (alpha + beta)` baseline even on frames with no dynamic
    objects, and applies smooth quadratic suppression `(1 - 0.85 * P_dyn^2)` without
    discontinuous threshold cliffs.

    Args:
        P_dyn: Per-pixel dynamic probability map of shape `(H, W)` in `[0, 1]`, or None (treated as 0).
        grad: Normalized gradient magnitude map `‖∇I‖` of shape `(H, W)` in `[0, 1]`.
        cfg: Configuration dictionary containing `saliency: {alpha, beta}` (or flat keys).

    Returns:
        Float32 saliency map `ρ(x, y)` of shape `(H, W)` bounded in `[0.0, 1.0]`.

    Raises:
        ValueError: If `P_dyn` and `grad` shapes do not match.
    """
    grad_map = np.asarray(grad, dtype=np.float32)
    h, w = grad_map.shape[:2]

    sal_cfg = cfg.get("saliency", cfg) if isinstance(cfg, Mapping) else {}
    alpha = np.float32(max(0.0, float(sal_cfg.get("alpha", 0.7))))
    beta = np.float32(max(0.0, float(sal_cfg.get("beta", 0.3))))
    denom = np.float32(max(float(alpha + beta), 1e-6))
    grad_clamped = np.clip(grad_map, np.float32(0.0), np.float32(1.0))

    if P_dyn is None:
        raw_rho = (alpha + beta * grad_clamped) / denom
    else:
        p_dyn_map = np.asarray(P_dyn, dtype=np.float32)
        if p_dyn_map.shape != (h, w):
            raise ValueError(f"P_dyn shape {p_dyn_map.shape} does not match grad shape {(h, w)}")
        p_clamped = np.clip(p_dyn_map, np.float32(0.0), np.float32(1.0))
        raw_rho = (alpha * (np.float32(1.0) - p_clamped) + beta * grad_clamped) / denom
        # Smooth quadratic attenuation suppresses high-confidence dynamic regions without a hard cliff
        raw_rho *= np.float32(1.0) - np.float32(0.85) * (p_clamped * p_clamped)

    np.clip(raw_rho, np.float32(0.0), np.float32(1.0), out=raw_rho)
    if bool(sal_cfg.get("minmax_norm", False)) and raw_rho.size:
        min_v = float(raw_rho.min())
        max_v = float(raw_rho.max())
        if max_v - min_v > 1e-6:
            raw_rho = (raw_rho - np.float32(min_v)) * np.float32(1.0 / (max_v - min_v))
    return raw_rho


def saliency_weighted_nms(
    kpts_xy: np.ndarray,
    scores: np.ndarray,
    saliency_map: np.ndarray,
    nfeatures: int,
    nms_radius: int = 4,
    grid_rows: int = 4,
    grid_cols: int = 8,
    nms_mode: str = "disk",
) -> np.ndarray:
    """Select up to `nfeatures` keypoints via saliency-proportional grid-stratified Euclidean NMS.

    Divides the image into `grid_rows x grid_cols` cells, allocates Pass-1 quota proportional to
    each cell's squared mean static saliency (so vehicle-occluded cells receive minimal budget
    while static cells receive higher quota), and enforces exact Euclidean minimum spacing
    `nms_radius` via a `3x3`-neighborhood spatial hash grid (eliminating bucket-border aliasing).

    Args:
        kpts_xy: Candidate keypoint pixel coordinates `(N, 2)` as `(u, v)`.
        scores: Candidate detector response scores `(N,)`.
        saliency_map: `H x W` saliency map `ρ(x, y)` from `rho()`.
        nfeatures: Target maximum number of keypoints to retain.
        nms_radius: Minimum Euclidean pixel distance between retained keypoints.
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

    # Combined priority: saliency suppresses dynamic clusters while preserving detector corner strength on static scenes
    combined = (rho_vals**2) * (0.15 + 0.85 * norm_scores)

    cell_h = max(1.0, h / float(grid_rows))
    cell_w = max(1.0, w / float(grid_cols))
    cell_r = np.clip((pts[:, 1] / cell_h).astype(np.int64), 0, grid_rows - 1)
    cell_c = np.clip((pts[:, 0] / cell_w).astype(np.int64), 0, grid_cols - 1)
    cell_ids = cell_r * grid_cols + cell_c

    # Allocate Pass-1 cell quotas: uniform on static scenes (including img_r where P_dyn=None),
    # and proportionally reduced on dynamic-occluded cells (mean rho < 0.50) so freed budget flows to static cells.
    num_cells = grid_rows * grid_cols
    r_edges = np.linspace(0, h, grid_rows + 1, dtype=np.int64)
    c_edges = np.linspace(0, w, grid_cols + 1, dtype=np.int64)
    cell_means = np.empty(num_cells, dtype=np.float64)
    for r_i in range(grid_rows):
        r0, r1 = int(r_edges[r_i]), max(int(r_edges[r_i]) + 1, int(r_edges[r_i + 1]))
        row_slice = saliency_map[r0:r1]
        for c_i in range(grid_cols):
            c0, c1 = int(c_edges[c_i]), max(int(c_edges[c_i]) + 1, int(c_edges[c_i + 1]))
            cell_means[r_i * grid_cols + c_i] = float(np.mean(row_slice[:, c0:c1]))

    if float(cell_means.min()) < 0.50:
        # Dynamic objects present: attenuate occluded cells quadratically, keep static cells uniform
        cell_weights = np.where(cell_means < 0.50, (cell_means / 0.50) ** 2, 1.0)
        w_sum = float(np.sum(cell_weights))
        if w_sum > 1e-9:
            cell_quotas = [int(np.ceil(nfeatures * (cw / w_sum))) for cw in cell_weights]
        else:
            flat_q = max(1, int(np.ceil(nfeatures / float(num_cells))))
            cell_quotas = [flat_q] * num_cells
    else:
        flat_q = max(1, int(np.ceil(nfeatures / float(num_cells))))
        cell_quotas = [flat_q] * num_cells

    r_nms = max(0, int(nms_radius))
    mode = str(nms_mode).lower().strip()
    global_order = np.argsort(-combined)
    cids = cell_ids.tolist()
    order_list = global_order.tolist()

    if mode == "grid":
        # Cell-strided occupancy grid NMS (step = max(1, r_nms)), matching pre-6388be3 density
        step = max(1, r_nms)
        gw = (w // step) + 1
        gh = (h // step) + 1
        occ = bytearray(gh * gw)
        u_g = (u // step).tolist()
        v_g = (v // step).tolist()

        cell_counts = [0] * num_cells
        selected: list[int] = []
        overflow: list[int] = []
        for idx in order_list:
            cell_key = v_g[idx] * gw + u_g[idx]
            if occ[cell_key]:
                continue
            cid = cids[idx]
            if cell_counts[cid] < cell_quotas[cid]:
                selected.append(idx)
                occ[cell_key] = 1
                cell_counts[cid] += 1
                if len(selected) >= nfeatures:
                    break
            else:
                overflow.append(idx)

        if len(selected) < nfeatures and overflow:
            for idx in overflow:
                cell_key = v_g[idx] * gw + u_g[idx]
                if occ[cell_key]:
                    continue
                selected.append(idx)
                occ[cell_key] = 1
                if len(selected) >= nfeatures:
                    break
        return np.asarray(selected[:nfeatures], dtype=np.int64)

    # Exact-radius O(1) pixel-level bytearray NMS: single byte lookup per candidate + C-speed slice stamp per kept point
    occ = bytearray(h * w)
    # Precompute circular row spans for Euclidean radius r_nms (dx^2 + dy^2 < r_nms^2)
    disk_spans: list[tuple[int, int]] = []
    if r_nms > 0:
        r2 = r_nms * r_nms
        for dy in range(-r_nms + 1, r_nms):
            dx_max = int(np.floor(np.sqrt(max(0, r2 - 1 - dy * dy))))
            disk_spans.append((dy, dx_max))
    stamp_cache: dict[int, bytes] = {}
    for _, dx_max in disk_spans:
        span_len = 2 * dx_max + 1
        if span_len not in stamp_cache:
            stamp_cache[span_len] = b"\x01" * span_len

    u_list = u.tolist()
    v_list = v.tolist()

    def _stamp(px: int, py: int) -> None:
        for dy, dx_max in disk_spans:
            ny = py + dy
            if 0 <= ny < h:
                x0 = px - dx_max
                if x0 < 0:
                    x0 = 0
                x1 = px + dx_max + 1
                if x1 > w:
                    x1 = w
                span = x1 - x0
                if span > 0:
                    off = ny * w + x0
                    occ[off : off + span] = stamp_cache.get(span) or (b"\x01" * span)

    cell_counts = [0] * num_cells
    selected: list[int] = []
    overflow: list[int] = []

    # Pass 1: Saliency-proportional grid-stratified selection
    for idx in order_list:
        px = u_list[idx]
        py = v_list[idx]
        if occ[py * w + px]:
            continue
        cid = cids[idx]
        if cell_counts[cid] < cell_quotas[cid]:
            selected.append(idx)
            if r_nms > 0:
                _stamp(px, py)
            cell_counts[cid] += 1
            if len(selected) >= nfeatures:
                break
        else:
            overflow.append(idx)

    # Pass 2: Fill any remaining slots from pre-sorted overflow
    if len(selected) < nfeatures and overflow:
        for idx in overflow:
            px = u_list[idx]
            py = v_list[idx]
            if occ[py * w + px]:
                continue
            selected.append(idx)
            if r_nms > 0:
                _stamp(px, py)
            if len(selected) >= nfeatures:
                break

    return np.asarray(selected[:nfeatures], dtype=np.int64)
