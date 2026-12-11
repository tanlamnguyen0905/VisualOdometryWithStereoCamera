"""3-Frame Temporal Consistency Check separating parked vs. moving dynamic instances.


Core idea:
    Semantic segmentation provides a *class prior* (`M(x, y) == 1` for `{car, person, ...}`),
    while multi-view geometry provides the *motion state* via 3-frame reprojection residuals:
        `e_i = || pi(T_{t <- t-2} * X_{t-2, i}) - x_{t, i} ||_2`
    - If `e_i > tau_motion` -> **Moving** (dynamic outlier / motion-compensation candidate).
    - If `e_i <= tau_motion` -> **Static** (e.g., parked car retained 100% as static landmark).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from semantic.dynamic_mask import dilate_mask, erode_instance_map, sample_at
from semantic.segmentation import get_semantic_cfg


def compute_reprojection_residual_vectors(
    pts3d_ref: np.ndarray,
    pts2d_curr: np.ndarray,
    T_curr_from_ref: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Compute signed 2-D pixel reprojection residual vectors `pi(T * X_ref) - x_curr`.

    Returns:
        `(N, 2)` float64 array of `(du, dv)` pixel residuals (`[inf, inf]` when `Z <= 1e-6`).
    """
    p3d = np.asarray(pts3d_ref, dtype=np.float64).reshape(-1, 3)
    p2d = np.asarray(pts2d_curr, dtype=np.float64).reshape(-1, 2)
    n = len(p3d)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    if len(p2d) != n:
        raise ValueError(f"pts3d_ref length {n} != pts2d_curr length {len(p2d)}")

    T = np.asarray(T_curr_from_ref, dtype=np.float64)
    K_mat = np.asarray(K, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]

    x_curr = (p3d @ R.T) + t.reshape(1, 3)
    z = x_curr[:, 2]
    valid_z = z > 1e-6

    vecs = np.full((n, 2), np.inf, dtype=np.float64)
    if np.any(valid_z):
        uv_h = x_curr[valid_z] @ K_mat.T
        uv = uv_h[:, :2] / uv_h[:, 2:3]
        vecs[valid_z] = uv - p2d[valid_z]

    return vecs


def compute_reprojection_residuals(
    pts3d_ref: np.ndarray,
    pts2d_curr: np.ndarray,
    T_curr_from_ref: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Compute Euclidean pixel reprojection residuals `||pi(T * X_ref) - x_curr||_2`.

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
    vecs = compute_reprojection_residual_vectors(pts3d_ref, pts2d_curr, T_curr_from_ref, K)
    if len(vecs) == 0:
        return np.empty((0,), dtype=np.float64)
    finite = np.all(np.isfinite(vecs), axis=1)
    residuals = np.full(len(vecs), np.inf, dtype=np.float64)
    if np.any(finite):
        residuals[finite] = np.linalg.norm(vecs[finite], axis=1)
    return residuals


def compute_stereo_ray_sensitivity(
    pts3d_ref: np.ndarray,
    T_curr_from_ref: np.ndarray,
    K: np.ndarray,
    baseline: float,
) -> np.ndarray:
    """Compute analytical 2-D pixel reprojection sensitivity `d(pi(T * X_ref)) / d(disparity)`.

    For a stereo landmark `X_ref = (X, Y, Z)^T` triangulated from a fixed left keypoint and
    disparity `d = f_x * b / Z`, a disparity perturbation shifts `X_ref` strictly along its viewing
    ray (`dX_ref / dd = -(Z / (f_x * b)) * X_ref`). Using scale invariance `J_pi(P) @ P == 0` at
    `P = R @ X_ref + t`, the 2-D pixel derivative wrt disparity simplifies in closed form to:
        `g_i = (Z_i / (f_x * b)) * J_pi(P_i) @ t`

    Args:
        pts3d_ref: `(N, 3)` reference 3D landmarks in `cam0` coordinates.
        T_curr_from_ref: `(4, 4)` `SE(3)` transform mapping reference to current camera coordinates.
        K: `(3, 3)` camera intrinsic matrix.
        baseline: Stereo baseline `b` in meters.

    Returns:
        `(N, 2)` float64 array of `(du/dd, dv/dd)` in `[px / px_disparity]` (`[0, 0]` if invalid).
    """
    p3d = np.asarray(pts3d_ref, dtype=np.float64).reshape(-1, 3)
    n = len(p3d)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)

    b = float(baseline)
    K_mat = np.asarray(K, dtype=np.float64)
    fx = float(K_mat[0, 0])
    fy = float(K_mat[1, 1])
    out = np.zeros((n, 2), dtype=np.float64)
    if b <= 1e-9 or fx <= 1e-9:
        return out

    T = np.asarray(T_curr_from_ref, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])

    finite_p = np.all(np.isfinite(p3d), axis=1)
    if not np.any(finite_p):
        return out

    P = np.zeros_like(p3d)
    P[finite_p] = (p3d[finite_p] @ R.T) + t.reshape(1, 3)
    z_ref = p3d[:, 2]
    pz = P[:, 2]
    valid = finite_p & (z_ref > 1e-6) & (pz > 1e-6)
    if np.any(valid):
        px = P[valid, 0]
        py = P[valid, 1]
        pzv = pz[valid]
        zv = z_ref[valid]
        inv_pz = 1.0 / pzv
        inv_pz2 = inv_pz * inv_pz
        scale = zv / (fx * b)
        out[valid, 0] = scale * fx * (tx * inv_pz - px * tz * inv_pz2)
        out[valid, 1] = scale * fy * (ty * inv_pz - py * tz * inv_pz2)
    return out


def compute_relative_residuals(
    residuals: np.ndarray,
    static_inlier_mask: np.ndarray,
    has_t2: Optional[np.ndarray] = None,
    e_base_cap: float = 2.0,
    min_static_anchors: int = 10,
) -> tuple[np.ndarray, dict[str, float]]:
    """Subtract clamped window-matched static-inlier median baseline from residuals.

    Separates 2-frame (`t-1 -> t`) and 3-frame (`t-2 -> t`) temporal windows when estimating the
    background ego-pose noise floor `e_base^(w)`, clamps `e_base^(w) <= e_base_cap` so a fallback
    pose cannot mask real moving vehicles, and falls back to `0.0` if fewer than
    `min_static_anchors` finite static inliers exist.

    Args:
        residuals: `(N,)` raw pixel reprojection residuals `e_i` (`inf` for invalid projections).
        static_inlier_mask: `(N,)` bool mask marking correspondences outside `M` that were accepted
            as RANSAC inliers of the static-anchor pose `T_rel_init`.
        has_t2: Optional `(N,)` bool mask (`True` for 3-frame residuals, `False` for 2-frame).
        e_base_cap: Maximum allowed baseline subtraction `e_max` in pixels (`default = 2.0`).
        min_static_anchors: Minimum finite static inliers required to activate baseline subtraction
            (`default = 10`).

    Returns:
        Tuple `(rel_residuals, diag)` where `rel_residuals` is `(N,)` float64 `max(0, e_i - e_base)`
        (preserving `inf`) and `diag` contains `e_base_2f`, `e_base_3f`, `e_base_eff`,
        `n_static_2f`, `n_static_3f`, and `used_relative`.
    """
    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    n = len(res)
    if n == 0:
        return np.empty((0,), dtype=np.float64), {
            "e_base_2f": 0.0,
            "e_base_3f": 0.0,
            "e_base_eff": 0.0,
            "n_static_2f": 0.0,
            "n_static_3f": 0.0,
            "used_relative": 0.0,
        }

    stat = np.asarray(static_inlier_mask, dtype=bool).reshape(-1)
    if len(stat) != n:
        raise ValueError(f"static_inlier_mask length {len(stat)} != residuals length {n}")

    if has_t2 is None:
        t2 = np.zeros(n, dtype=bool)
    else:
        t2 = np.asarray(has_t2, dtype=bool).reshape(-1)
        if len(t2) != n:
            raise ValueError(f"has_t2 length {len(t2)} != residuals length {n}")

    cap = max(0.0, float(e_base_cap))
    n_min = max(1, int(min_static_anchors))

    finite = np.isfinite(res)
    stat_finite = stat & finite
    s2_vals = res[stat_finite & (~t2)]
    s3_vals = res[stat_finite & t2]
    all_vals = res[stat_finite]

    if len(all_vals) >= n_min:
        global_base = min(float(np.median(all_vals)), cap)
        used_rel = 1.0
    else:
        global_base = 0.0
        used_rel = 0.0

    e_base_2f = min(float(np.median(s2_vals)), cap) if len(s2_vals) >= n_min else global_base
    e_base_3f = min(float(np.median(s3_vals)), cap) if len(s3_vals) >= n_min else global_base

    rel = res.copy()
    m2 = finite & (~t2)
    m3 = finite & t2
    if np.any(m2):
        rel[m2] = np.maximum(0.0, res[m2] - e_base_2f)
    if np.any(m3):
        rel[m3] = np.maximum(0.0, res[m3] - e_base_3f)

    n_fin = int(np.sum(finite))
    if n_fin > 0:
        n_f2 = int(np.sum(m2))
        n_f3 = int(np.sum(m3))
        e_base_eff = (n_f2 * e_base_2f + n_f3 * e_base_3f) / float(n_fin)
    else:
        e_base_eff = 0.0

    return rel, {
        "e_base_2f": float(e_base_2f),
        "e_base_3f": float(e_base_3f),
        "e_base_eff": float(e_base_eff),
        "n_static_2f": float(len(s2_vals)),
        "n_static_3f": float(len(s3_vals)),
        "used_relative": float(used_rel),
    }


def compute_gated_relative_residuals(
    residuals: np.ndarray,
    static_inlier_mask: np.ndarray,
    has_t2: Optional[np.ndarray] = None,
    e0: float = 0.90,
    rho_lo: float = 0.30,
    rho_hi: float = 0.55,
    err_lo: float = 1.50,
    err_hi: float = 2.50,
    shift_min: float = -0.50,
    shift_max: float = 0.70,
    min_static_anchors: int = 10,
) -> tuple[np.ndarray, dict[str, float]]:
    """Reliability-gated, noise-floor-centered residual adjustment.

    Computes a smooth reliability weight `gamma = gamma_ratio(rho_static) * gamma_err(e_med) in [0, 1]`
    so that:
      - When a large truck covers most of the frame (`rho_static <= rho_lo`) OR the static-anchor
        pose fails (`e_med >= err_hi`), `gamma -> 0` and the effective threshold smoothly falls back
        to the hard safety threshold `tau_motion` (e.g. `2.5 px`) with zero discontinuity.
      - On clean straight frames (`e_med < e0`, high `rho_static`), the effective threshold tightens
        down to `tau_motion + shift_min` (e.g. `2.0 px`) to catch slow-starting vehicles at intersections.
      - On sharp curves with ample static anchors (`e_med > e0`), the threshold relaxes smoothly up
        to `tau_motion + shift_max` (e.g. `3.2 px`) to preserve parked cars.

    Mathematically, `max(0, e_i - delta_shift) > tau_motion` is exact-equivalent to
    `e_i > tau_motion + delta_shift` for both positive and negative `delta_shift`.
    """
    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    n = len(res)
    if n == 0:
        return np.empty((0,), dtype=np.float64), {
            "e_base_2f": 0.0,
            "e_base_3f": 0.0,
            "e_base_eff": 0.0,
            "gamma_eff": 0.0,
            "rho_static": 0.0,
            "shift_eff": 0.0,
            "used_relative": 0.0,
        }

    stat = np.asarray(static_inlier_mask, dtype=bool).reshape(-1)
    if len(stat) != n:
        raise ValueError(f"static_inlier_mask length {len(stat)} != residuals length {n}")

    if has_t2 is None:
        t2 = np.zeros(n, dtype=bool)
    else:
        t2 = np.asarray(has_t2, dtype=bool).reshape(-1)
        if len(t2) != n:
            raise ValueError(f"has_t2 length {len(t2)} != residuals length {n}")

    n_min = max(1, int(min_static_anchors))
    finite = np.isfinite(res)
    n_fin = int(np.sum(finite))
    stat_finite = stat & finite
    s2_vals = res[stat_finite & (~t2)]
    s3_vals = res[stat_finite & t2]
    all_vals = res[stat_finite]

    rho_static = float(len(all_vals)) / float(max(1, n_fin))
    rho_span = max(1e-6, float(rho_hi) - float(rho_lo))
    gamma_ratio = float(np.clip((rho_static - float(rho_lo)) / rho_span, 0.0, 1.0))

    if len(all_vals) >= n_min:
        med_global = float(np.median(all_vals))
        used_rel = 1.0
    else:
        med_global = 0.0
        gamma_ratio = 0.0
        used_rel = 0.0

    med_2f = float(np.median(s2_vals)) if len(s2_vals) >= n_min else med_global
    med_3f = float(np.median(s3_vals)) if len(s3_vals) >= n_min else med_global

    err_span = max(1e-6, float(err_hi) - float(err_lo))
    gamma_err_2f = float(np.clip((float(err_hi) - med_2f) / err_span, 0.0, 1.0))
    gamma_err_3f = float(np.clip((float(err_hi) - med_3f) / err_span, 0.0, 1.0))

    gamma_2f = gamma_ratio * gamma_err_2f
    gamma_3f = gamma_ratio * gamma_err_3f

    shift_2f = gamma_2f * float(np.clip(med_2f - float(e0), float(shift_min), float(shift_max)))
    shift_3f = gamma_3f * float(np.clip(med_3f - float(e0), float(shift_min), float(shift_max)))

    rel = res.copy()
    m2 = finite & (~t2)
    m3 = finite & t2
    if np.any(m2):
        rel[m2] = np.maximum(0.0, res[m2] - shift_2f)
    if np.any(m3):
        rel[m3] = np.maximum(0.0, res[m3] - shift_3f)

    if n_fin > 0:
        n_f2 = int(np.sum(m2))
        n_f3 = int(np.sum(m3))
        e_base_eff = (n_f2 * med_2f + n_f3 * med_3f) / float(n_fin)
        gamma_eff = (n_f2 * gamma_2f + n_f3 * gamma_3f) / float(n_fin)
        shift_eff = (n_f2 * shift_2f + n_f3 * shift_3f) / float(n_fin)
    else:
        e_base_eff = 0.0
        gamma_eff = 0.0
        shift_eff = 0.0

    return rel, {
        "e_base_2f": float(med_2f),
        "e_base_3f": float(med_3f),
        "e_base_eff": float(e_base_eff),
        "gamma_eff": float(gamma_eff),
        "rho_static": float(rho_static),
        "shift_eff": float(shift_eff),
        "used_relative": float(used_rel),
    }


def _fit_robust_cov2d(
    vecs: np.ndarray,
    min_sigma_px: float = 0.35,
    trim_quantile: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate robust 2-D mean and regularized covariance matrix from static residual vectors."""
    mu = np.median(vecs, axis=0)
    centered = vecs - mu
    norms = np.linalg.norm(centered, axis=1)
    if len(vecs) >= 6 and 0.0 < trim_quantile < 1.0:
        cutoff = float(np.quantile(norms, trim_quantile))
        kept = centered[norms <= cutoff]
        if len(kept) >= 4:
            centered = kept
    cov = (centered.T @ centered) / float(max(1, len(centered) - 1))
    cov = cov + (float(min_sigma_px) ** 2) * np.eye(2, dtype=np.float64)
    return mu, cov


def _eval_per_point_chi2(
    d_vecs: np.ndarray,
    base_cov: np.ndarray,
    g_sub: np.ndarray,
    z_sub: np.ndarray,
    g_med: float,
    disparity_sigma_px: float,
    depth_far_m: float,
    depth_far_alpha: float,
) -> tuple[np.ndarray, float]:
    """Evaluate closed-form 2x2 Mahalanobis scores with excess stereo-ray and far-depth covariance."""
    gn2 = g_sub[:, 0] * g_sub[:, 0] + g_sub[:, 1] * g_sub[:, 1]
    sig_d2 = float(disparity_sigma_px) ** 2
    excess_w = sig_d2 * np.maximum(0.0, 1.0 - (g_med * g_med) / (gn2 + 1e-9))

    z_far = max(1e-3, float(depth_far_m))
    far_var = (float(depth_far_alpha) * np.maximum(0.0, (z_sub - z_far) / z_far)) ** 2

    c00 = base_cov[0, 0] + excess_w * (g_sub[:, 0] * g_sub[:, 0]) + far_var
    c01 = base_cov[0, 1] + excess_w * (g_sub[:, 0] * g_sub[:, 1])
    c11 = base_cov[1, 1] + excess_w * (g_sub[:, 1] * g_sub[:, 1]) + far_var

    det = np.maximum(c00 * c11 - c01 * c01, 1e-12)
    du = d_vecs[:, 0]
    dv = d_vecs[:, 1]
    scores = (c11 * du * du - 2.0 * c01 * du * dv + c00 * dv * dv) / det
    sig_mean = float(np.sqrt(np.mean(0.5 * (c00 + c11)))) if len(c00) > 0 else 0.0
    return scores, sig_mean


def compute_chi2_scores(
    residual_vecs: np.ndarray,
    static_inlier_mask: np.ndarray,
    has_t2: Optional[np.ndarray] = None,
    min_sigma_px: float = 0.35,
    min_static_anchors: int = 10,
    ray_sensitivity: Optional[np.ndarray] = None,
    depths_ref: Optional[np.ndarray] = None,
    disparity_sigma_px: float = 0.70,
    depth_far_m: float = 20.0,
    depth_far_alpha: float = 0.35,
    fallback_sigma_px: float = 1.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute dimensionless squared Mahalanobis (`chi^2_2`) scores without a fixed pixel threshold.

    Estimates a robust 2x2 residual covariance `Sigma^(w)` from static RANSAC inliers per temporal
    window `w in {2, 3}`. When `ray_sensitivity` / `depths_ref` are supplied, augments each point's
    covariance with excess analytical stereo-ray disparity uncertainty and far-range depth decay:
        `Sigma_{r, i} = Sigma^(w) + Delta_Sigma_{ray, i} + sigma_far^2(Z_i) * I_2`
        `d_i^2 = (e_i - mu^(w))^T Sigma_{r, i}^-1 (e_i - mu^(w))  ~  chi^2_2`
    Compare against standard chi-square critical values (`5.991` at 95% or `9.210` at 99%).
    """
    vecs = np.asarray(residual_vecs, dtype=np.float64).reshape(-1, 2)
    n = len(vecs)
    if n == 0:
        return np.empty((0,), dtype=np.float64), {"e_base_eff": 0.0, "sigma_eff": 0.0, "used_relative": 0.0}

    stat = np.asarray(static_inlier_mask, dtype=bool).reshape(-1)
    if len(stat) != n:
        raise ValueError(f"static_inlier_mask length {len(stat)} != residual_vecs length {n}")

    if has_t2 is None:
        t2 = np.zeros(n, dtype=bool)
    else:
        t2 = np.asarray(has_t2, dtype=bool).reshape(-1)
        if len(t2) != n:
            raise ValueError(f"has_t2 length {len(t2)} != residual_vecs length {n}")

    use_depth_cov = (ray_sensitivity is not None) or (depths_ref is not None)
    n_min = max(4, int(min_static_anchors))
    finite = np.all(np.isfinite(vecs), axis=1)
    stat_fin = stat & finite
    s2 = vecs[stat_fin & (~t2)]
    s3 = vecs[stat_fin & t2]
    all_s = vecs[stat_fin]

    fb_var = (max(float(min_sigma_px), float(fallback_sigma_px)) ** 2) if use_depth_cov else 1.0
    fallback_cov = fb_var * np.eye(2, dtype=np.float64)
    fallback_mu = np.zeros(2, dtype=np.float64)

    if len(all_s) >= n_min:
        mu_g, cov_g = _fit_robust_cov2d(all_s, min_sigma_px=min_sigma_px)
        used_rel = 1.0
    else:
        mu_g, cov_g = fallback_mu, fallback_cov
        used_rel = 0.0

    mu_2, cov_2 = _fit_robust_cov2d(s2, min_sigma_px=min_sigma_px) if len(s2) >= n_min else (mu_g, cov_g)
    mu_3, cov_3 = _fit_robust_cov2d(s3, min_sigma_px=min_sigma_px) if len(s3) >= n_min else (mu_g, cov_g)

    scores = np.full(n, np.inf, dtype=np.float64)
    centered_vecs = np.full_like(vecs, np.inf, dtype=np.float64)
    m2 = finite & (~t2)
    m3 = finite & t2
    if np.any(m2):
        centered_vecs[m2] = vecs[m2] - mu_2
    if np.any(m3):
        centered_vecs[m3] = vecs[m3] - mu_3

    if not use_depth_cov:
        inv_2 = np.linalg.inv(cov_2)
        inv_3 = np.linalg.inv(cov_3)
        if np.any(m2):
            d2 = centered_vecs[m2]
            scores[m2] = np.einsum("ni,ij,nj->n", d2, inv_2, d2)
        if np.any(m3):
            d3 = centered_vecs[m3]
            scores[m3] = np.einsum("ni,ij,nj->n", d3, inv_3, d3)
        sig_2 = float(np.sqrt(0.5 * np.trace(cov_2)))
        sig_3 = float(np.sqrt(0.5 * np.trace(cov_3)))
    else:
        if ray_sensitivity is not None:
            g_arr = np.asarray(ray_sensitivity, dtype=np.float64).reshape(-1, 2)
            if len(g_arr) != n:
                raise ValueError(f"ray_sensitivity length {len(g_arr)} != residual_vecs length {n}")
            g_arr = np.where(np.isfinite(g_arr), g_arr, 0.0)
        else:
            g_arr = np.zeros((n, 2), dtype=np.float64)

        if depths_ref is not None:
            z_arr = np.asarray(depths_ref, dtype=np.float64).reshape(-1)
            if len(z_arr) != n:
                raise ValueError(f"depths_ref length {len(z_arr)} != residual_vecs length {n}")
            z_arr = np.where(np.isfinite(z_arr) & (z_arr > 0.0), z_arr, 0.0)
        else:
            z_arr = np.zeros(n, dtype=np.float64)

        g_norms = np.linalg.norm(g_arr, axis=1)
        g_med_g = float(np.median(g_norms[stat_fin])) if len(all_s) >= n_min else 0.0
        g_med_2 = float(np.median(g_norms[stat_fin & (~t2)])) if len(s2) >= n_min else g_med_g
        g_med_3 = float(np.median(g_norms[stat_fin & t2])) if len(s3) >= n_min else g_med_g

        sig_2 = float(np.sqrt(0.5 * np.trace(cov_2)))
        sig_3 = float(np.sqrt(0.5 * np.trace(cov_3)))
        if np.any(m2):
            scores[m2], sig_2 = _eval_per_point_chi2(
                centered_vecs[m2],
                cov_2,
                g_arr[m2],
                z_arr[m2],
                g_med_2,
                disparity_sigma_px=disparity_sigma_px,
                depth_far_m=depth_far_m,
                depth_far_alpha=depth_far_alpha,
            )
        if np.any(m3):
            scores[m3], sig_3 = _eval_per_point_chi2(
                centered_vecs[m3],
                cov_3,
                g_arr[m3],
                z_arr[m3],
                g_med_3,
                disparity_sigma_px=disparity_sigma_px,
                depth_far_m=depth_far_m,
                depth_far_alpha=depth_far_alpha,
            )

    n_fin = int(np.sum(finite))
    sigma_eff = (int(np.sum(m2)) * sig_2 + int(np.sum(m3)) * sig_3) / float(n_fin) if n_fin > 0 else 0.0
    return scores, {
        "e_base_eff": float(sigma_eff),
        "sigma_eff": float(sigma_eff),
        "used_relative": float(used_rel),
        "centered_vecs": centered_vecs,
    }


def compute_mad_scores(
    residuals: np.ndarray,
    static_inlier_mask: np.ndarray,
    has_t2: Optional[np.ndarray] = None,
    min_sigma_px: float = 0.35,
    min_static_anchors: int = 10,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute dimensionless robust MAD Z-scores without a fixed pixel threshold.

    Per temporal window `w in {2, 3}` on static RANSAC inliers:
        `m^(w) = median(e_static)`, `sigma^(w) = max(1.4826 * MAD(e_static), min_sigma_px)`
        `z_i = max(0, e_i - m^(w)) / sigma^(w)`
    Compare against the universal statistical 3-sigma threshold (`z_i > 3.0`).
    """
    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    n = len(res)
    if n == 0:
        return np.empty((0,), dtype=np.float64), {"e_base_eff": 0.0, "sigma_eff": 0.0, "used_relative": 0.0}

    stat = np.asarray(static_inlier_mask, dtype=bool).reshape(-1)
    if len(stat) != n:
        raise ValueError(f"static_inlier_mask length {len(stat)} != residuals length {n}")

    if has_t2 is None:
        t2 = np.zeros(n, dtype=bool)
    else:
        t2 = np.asarray(has_t2, dtype=bool).reshape(-1)
        if len(t2) != n:
            raise ValueError(f"has_t2 length {len(t2)} != residuals length {n}")

    n_min = max(4, int(min_static_anchors))
    sig_floor = max(1e-3, float(min_sigma_px))
    finite = np.isfinite(res)
    stat_fin = stat & finite
    s2 = res[stat_fin & (~t2)]
    s3 = res[stat_fin & t2]
    all_s = res[stat_fin]

    def _med_sig(vals: np.ndarray) -> tuple[float, float]:
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        return med, max(1.4826 * mad, sig_floor)

    if len(all_s) >= n_min:
        med_g, sig_g = _med_sig(all_s)
        used_rel = 1.0
    else:
        med_g, sig_g = 0.0, 1.0
        used_rel = 0.0

    med_2, sig_2 = _med_sig(s2) if len(s2) >= n_min else (med_g, sig_g)
    med_3, sig_3 = _med_sig(s3) if len(s3) >= n_min else (med_g, sig_g)

    scores = np.full(n, np.inf, dtype=np.float64)
    m2 = finite & (~t2)
    m3 = finite & t2
    if np.any(m2):
        scores[m2] = np.maximum(0.0, res[m2] - med_2) / sig_2
    if np.any(m3):
        scores[m3] = np.maximum(0.0, res[m3] - med_3) / sig_3

    n_fin = int(np.sum(finite))
    if n_fin > 0:
        n_f2, n_f3 = int(np.sum(m2)), int(np.sum(m3))
        med_eff = (n_f2 * med_2 + n_f3 * med_3) / float(n_fin)
        sig_eff = (n_f2 * sig_2 + n_f3 * sig_3) / float(n_fin)
    else:
        med_eff, sig_eff = 0.0, 0.0

    return scores, {
        "e_base_eff": float(med_eff),
        "sigma_eff": float(sig_eff),
        "used_relative": float(used_rel),
    }


def filter_dynamic(
    M: np.ndarray,
    residuals: np.ndarray,
    cfg: Mapping[str, Any],
    pts2d: Optional[np.ndarray] = None,
    instance_ids: Optional[np.ndarray] = None,
    min_instance_votes: int = 2,
) -> np.ndarray:
    """Classify potentially dynamic pixels or keypoints into *Moving* vs. *Static*.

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
    sem = get_semantic_cfg(cfg)
    mode = str(sem.get("mode", "hard_temporal")).lower().strip()
    rel_enabled = bool(sem.get("relative_motion", False))
    rel_mode = str(sem.get("relative_mode", "shift")).lower().strip()
    vote_erosion = max(0, int(sem.get("vote_erosion", 0) or 0))
    moving_dilation = max(0, int(sem.get("moving_dilation", 0) or 0))
    if rel_enabled and rel_mode == "chi2":
        tau_motion = float(sem.get("chi2_thresh", 9.210))
    elif rel_enabled and rel_mode == "mad":
        tau_motion = float(sem.get("mad_k", 3.0))
    elif rel_enabled and sem.get("tau_delta") is not None:
        tau_motion = float(sem["tau_delta"])
    else:
        tau_motion = float(sem.get("tau_motion", 2.5))

    M_bool = np.asarray(M, dtype=bool)
    res_arr = np.asarray(residuals, dtype=np.float64)

    # Mode 1: 2-D pixel-grid residuals (exact shape parity with M)
    if pts2d is None and res_arr.ndim == 2:
        if res_arr.shape != M_bool.shape:
            raise ValueError(f"M shape {M_bool.shape} != residuals shape {res_arr.shape}")
        if mode == "mask_only" or tau_motion <= 0.0:
            return M_bool.copy()

        moving = M_bool & np.isfinite(res_arr) & (res_arr > tau_motion)
        if instance_ids is not None:
            inst = np.asarray(instance_ids)
            if inst.shape == M_bool.shape:
                core_inst = erode_instance_map(inst, vote_erosion) if vote_erosion > 0 else inst
                out = np.zeros_like(M_bool, dtype=bool)
                static_ids_2d: list[int] = []
                for iid in np.unique(inst[M_bool]):
                    if iid <= 0:
                        continue
                    sel = M_bool & (inst == iid)
                    core_r = res_arr[M_bool & (core_inst == iid)]
                    core_r = core_r[np.isfinite(core_r)]
                    if len(core_r) >= min_instance_votes:
                        valid_r = core_r
                    else:
                        valid_r = res_arr[sel]
                        valid_r = valid_r[np.isfinite(valid_r)]
                    if len(valid_r) >= min_instance_votes:
                        if float(np.median(valid_r)) > tau_motion:
                            out[sel] = True
                        else:
                            static_ids_2d.append(int(iid))
                    else:
                        out[sel] = moving[sel]
                        if not np.any(out[sel]):
                            static_ids_2d.append(int(iid))
                # Preserve any dynamic pixels outside labeled instances (e.g. dilated border)
                uninst = M_bool & (inst <= 0)
                out[uninst] = moving[uninst]
                if moving_dilation > 0 and np.any(out):
                    out_dil = dilate_mask(out.astype(np.uint8), moving_dilation).astype(bool)
                    if static_ids_2d:
                        prot_core = core_inst if vote_erosion > 0 else erode_instance_map(inst, max(1, moving_dilation // 2))
                        out_dil &= ~np.isin(prot_core, static_ids_2d)
                    out = out | out_dil
                return out
        if moving_dilation > 0 and np.any(moving):
            return dilate_mask(moving.astype(np.uint8), moving_dilation).astype(bool)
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
    moving_inst_ids: list[int] = []
    static_inst_ids: list[int] = []
    core_map: Optional[np.ndarray] = None
    kp_inst: Optional[np.ndarray] = None

    if instance_ids is not None:
        inst_map = np.asarray(instance_ids)
        if inst_map.shape == M_bool.shape:
            kp_inst = sample_at(inst_map, pts, fill_value=0)
            if vote_erosion > 0:
                core_map = erode_instance_map(inst_map, vote_erosion)
                kp_core = sample_at(core_map, pts, fill_value=0)
            else:
                kp_core = kp_inst

            unique_ids = np.unique(kp_inst[on_dynamic & (kp_inst > 0)])
            for iid in unique_ids:
                sel = on_dynamic & (kp_inst == iid)
                core_vals = res_arr[on_dynamic & (kp_core == iid) & finite_r]
                if len(core_vals) >= min_instance_votes:
                    vote_vals = core_vals
                else:
                    vote_vals = res_arr[sel & finite_r]

                if len(vote_vals) >= min_instance_votes:
                    inst_is_moving = float(np.median(vote_vals)) > tau_motion
                    is_moving[sel] = inst_is_moving
                    if inst_is_moving:
                        moving_inst_ids.append(int(iid))
                    else:
                        static_inst_ids.append(int(iid))
                else:
                    if np.any(is_moving[sel]):
                        moving_inst_ids.append(int(iid))
                    else:
                        static_inst_ids.append(int(iid))

    # Asymmetric morphology Step 2: dilate confirmed moving objects to sweep silhouette boundary bleed
    if moving_dilation > 0 and M_bool.ndim == 2:
        h, w = M_bool.shape[:2]
        M_mov_pix = np.zeros((h, w), dtype=bool)
        if instance_ids is not None and np.asarray(instance_ids).shape == (h, w) and kp_inst is not None:
            inst_map = np.asarray(instance_ids)
            if moving_inst_ids:
                M_mov_pix |= np.isin(inst_map, moving_inst_ids)
            uninst_mov = is_moving & (kp_inst <= 0)
            if np.any(uninst_mov):
                mp = pts[uninst_mov]
                u = np.clip(np.round(mp[:, 0]).astype(np.int64), 0, w - 1)
                v = np.clip(np.round(mp[:, 1]).astype(np.int64), 0, h - 1)
                M_mov_pix[v, u] = True
        elif np.any(is_moving):
            mp = pts[is_moving]
            u = np.clip(np.round(mp[:, 0]).astype(np.int64), 0, w - 1)
            v = np.clip(np.round(mp[:, 1]).astype(np.int64), 0, h - 1)
            M_mov_pix[v, u] = True

        if np.any(M_mov_pix):
            M_mov_dil = dilate_mask(M_mov_pix.astype(np.uint8), moving_dilation).astype(bool)
            if static_inst_ids and instance_ids is not None and np.asarray(instance_ids).shape == (h, w):
                inst_map = np.asarray(instance_ids)
                prot_core = core_map if core_map is not None else erode_instance_map(inst_map, max(1, moving_dilation // 2))
                M_mov_dil &= ~np.isin(prot_core, static_inst_ids)
            in_halo = sample_at(M_mov_dil, pts, fill_value=False).astype(bool)
            is_moving = is_moving | in_halo

    return is_moving


@dataclass
class DynamicFilterOutput:
    """Dual-gate output of stateful object-level motion classification (Package 2).

    Attributes:
        is_moving: `(N,)` bool Gate 1 mask (includes `moving_dilation` halo) for `M2` hard-drop
            and `M2b`/`M3` soft down-weighting.
        icp_eligible: `(N,)` bool Gate 2 mask strictly marking keypoints on rigid instances that
            passed coherence and posterior log-odds thresholds (never contaminated by halo spillover).
        core_mask_kpts: `(N,)` bool mask marking keypoints inside the eroded interior core `I_core`.
        moving_instance_ids: Confirmed moving instance IDs (prior to halo spillover).
        instance_log_odds: Posterior dynamic log-odds `{inst_id: L_t}` propagated to frame `t+1`.
        instance_coherence: Directional coherence `{inst_id: kappa_j in [0, 1]}`.
    """

    is_moving: np.ndarray
    icp_eligible: np.ndarray
    core_mask_kpts: np.ndarray
    moving_instance_ids: list[int]
    instance_log_odds: dict[int, float]
    instance_coherence: dict[int, float]


def compute_directional_coherence(vecs_sub: np.ndarray, reg_sigma_px: float = 0.35) -> float:
    """Compute noise-regularized 2-D directional resultant coherence `kappa in [0, 1]`.

    For bias-centered 2-D residual vectors `r_i`, maps each vector to `u_i = r_i / (||r_i|| + sigma_0)`
    and returns `||mean(u_i)||_2`. Unlike raw vector-sum ratios, a single gross ORB outlier (`25 px`)
    cannot dominate the mean (`<= 1/m`), sub-noise jitter (`<< sigma_0`) shrinks smoothly toward `0`,
    and coherent rigid-body translations yield `kappa >= 0.70`.
    """
    v = np.asarray(vecs_sub, dtype=np.float64).reshape(-1, 2)
    if len(v) == 0:
        return 0.0
    fin = np.all(np.isfinite(v), axis=1)
    v = v[fin]
    if len(v) == 0:
        return 0.0
    reg = max(1e-6, float(reg_sigma_px))
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    u = v / (norms + reg)
    return float(np.clip(np.linalg.norm(np.mean(u, axis=0)), 0.0, 1.0))


def filter_dynamic_stateful(
    M: np.ndarray,
    residuals: np.ndarray,
    cfg: Mapping[str, Any],
    pts2d: np.ndarray,
    instance_ids: Optional[np.ndarray] = None,
    residual_vecs: Optional[np.ndarray] = None,
    prior_log_odds: Optional[np.ndarray] = None,
    min_instance_votes: int = 2,
) -> DynamicFilterOutput:
    """Stateful dual-gate motion classifier combining core morphology, 2-D coherence, and Log-Odds."""
    sem = get_semantic_cfg(cfg)
    mode = str(sem.get("mode", "hard_temporal")).lower().strip()
    rel_enabled = bool(sem.get("relative_motion", False))
    rel_mode = str(sem.get("relative_mode", "shift")).lower().strip()
    vote_erosion = max(0, int(sem.get("vote_erosion", 0) or 0))
    moving_dilation = max(0, int(sem.get("moving_dilation", 0) or 0))

    coherence_enabled = bool(sem.get("coherence_enabled", False))
    kappa_low = float(sem.get("coherence_low", 0.42))
    kappa_high = float(sem.get("coherence_high", 0.72))
    kappa_icp = float(sem.get("coherence_icp", 0.55))
    chi2_low = float(sem.get("chi2_coherent_thresh", 4.605))
    chi2_high = float(sem.get("chi2_incoherent_thresh", 9.210))
    chi2_icp_min = float(sem.get("chi2_icp_thresh", 5.991))
    reg_sigma_px = float(sem.get("min_sigma_px", 0.35))

    log_odds_enabled = bool(sem.get("log_odds_enabled", False))
    lo_decay = float(sem.get("log_odds_decay", 0.90))
    lo_min = float(sem.get("log_odds_min", -2.20))
    lo_max = float(sem.get("log_odds_max", 2.40))
    lo_mov_thresh = float(sem.get("log_odds_mov_thresh", 0.50))
    lo_icp_thresh = float(sem.get("log_odds_icp_thresh", 1.15))

    if rel_enabled and rel_mode == "chi2":
        tau_motion = float(sem.get("chi2_thresh", 9.210))
    elif rel_enabled and rel_mode == "mad":
        tau_motion = float(sem.get("mad_k", 3.0))
    elif rel_enabled and sem.get("tau_delta") is not None:
        tau_motion = float(sem["tau_delta"])
    else:
        tau_motion = float(sem.get("tau_motion", 2.5))

    M_bool = np.asarray(M, dtype=bool)
    res_arr = np.asarray(residuals, dtype=np.float64).reshape(-1)
    pts = np.asarray(pts2d, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if len(res_arr) != n:
        raise ValueError(f"pts2d length {n} != residuals length {len(res_arr)}")
    if n == 0:
        empty_b = np.empty((0,), dtype=bool)
        return DynamicFilterOutput(empty_b, empty_b.copy(), empty_b.copy(), [], {}, {})

    vecs_arr: Optional[np.ndarray] = None
    if residual_vecs is not None:
        vecs_arr = np.asarray(residual_vecs, dtype=np.float64).reshape(-1, 2)
        if len(vecs_arr) != n:
            raise ValueError(f"residual_vecs length {len(vecs_arr)} != pts2d length {n}")

    prior_lo: Optional[np.ndarray] = None
    if prior_log_odds is not None:
        prior_lo = np.asarray(prior_log_odds, dtype=np.float64).reshape(-1)
        if len(prior_lo) != n:
            prior_lo = None

    on_dynamic = sample_at(M_bool, pts, fill_value=False).astype(bool)
    if mode == "mask_only" or tau_motion <= 0.0:
        return DynamicFilterOutput(on_dynamic, np.zeros(n, dtype=bool), on_dynamic.copy(), [], {}, {})

    finite_r = np.isfinite(res_arr)
    is_moving = on_dynamic & finite_r & (res_arr > tau_motion)
    icp_eligible = np.zeros(n, dtype=bool)
    core_mask_kpts = on_dynamic.copy()
    moving_inst_ids: list[int] = []
    static_inst_ids: list[int] = []
    inst_log_odds: dict[int, float] = {}
    inst_coherence: dict[int, float] = {}
    core_map: Optional[np.ndarray] = None
    kp_inst: Optional[np.ndarray] = None

    if instance_ids is not None:
        inst_map = np.asarray(instance_ids)
        if inst_map.shape == M_bool.shape:
            kp_inst = sample_at(inst_map, pts, fill_value=0)
            if vote_erosion > 0:
                core_map = erode_instance_map(inst_map, vote_erosion)
                kp_core = sample_at(core_map, pts, fill_value=0)
            else:
                kp_core = kp_inst
            core_mask_kpts = on_dynamic & (kp_core > 0)

            unique_ids = np.unique(kp_inst[on_dynamic & (kp_inst > 0)])
            is_chi2_mode = rel_enabled and rel_mode == "chi2"
            for iid in unique_ids:
                iid_int = int(iid)
                sel = on_dynamic & (kp_inst == iid)
                core_fin = on_dynamic & (kp_core == iid) & finite_r
                use_sel = core_fin if int(np.sum(core_fin)) >= min_instance_votes else (sel & finite_r)
                vote_vals = res_arr[use_sel]
                m_votes = len(vote_vals)

                if vecs_arr is not None and m_votes >= 1:
                    kappa_j = compute_directional_coherence(vecs_arr[use_sel], reg_sigma_px=reg_sigma_px)
                else:
                    kappa_j = 1.0
                inst_coherence[iid_int] = kappa_j

                if m_votes >= min_instance_votes:
                    tau_eff = tau_motion
                    if coherence_enabled and vecs_arr is not None and m_votes >= 3:
                        if is_chi2_mode:
                            if kappa_j < kappa_low:
                                tau_eff = max(tau_motion, chi2_high)
                            elif kappa_j >= kappa_high and float(np.mean(vote_vals > chi2_low)) >= 0.50:
                                tau_eff = min(tau_motion, chi2_low)
                        else:
                            if kappa_j < kappa_low:
                                tau_eff = tau_motion * 1.25
                            elif kappa_j >= kappa_high and float(np.mean(vote_vals > 0.85 * tau_motion)) >= 0.50:
                                tau_eff = tau_motion * 0.85

                    d_med = float(np.median(vote_vals))
                    geom_moving = d_med > tau_eff
                    strong_thresh = chi2_high if is_chi2_mode else (1.35 * tau_motion)
                    quiet_thresh = chi2_low if is_chi2_mode else (0.80 * tau_motion)
                    coherence_icp_ok = (not coherence_enabled) or (vecs_arr is None) or (kappa_j >= kappa_icp) or (m_votes < 3)
                    is_strong = (d_med > strong_thresh) and coherence_icp_ok

                    if log_odds_enabled:
                        l_prior = 0.0
                        if prior_lo is not None:
                            h_vals = prior_lo[use_sel]
                            h_vals = h_vals[np.isfinite(h_vals) & (np.abs(h_vals) > 1e-6)]
                            if len(h_vals) < 2:
                                h_all = prior_lo[sel]
                                h_vals = h_all[np.isfinite(h_all) & (np.abs(h_all) > 1e-6)]
                            if len(h_vals) >= 2:
                                l_prior = lo_decay * float(np.median(h_vals))

                        if is_strong:
                            delta_l = 1.65
                        elif geom_moving:
                            delta_l = 1.00
                        elif d_med > quiet_thresh:
                            delta_l = -0.25
                        else:
                            delta_l = -0.95

                        l_post = float(np.clip(l_prior + delta_l, lo_min, lo_max))
                        inst_log_odds[iid_int] = l_post
                        inst_is_moving = l_post > lo_mov_thresh
                        active_floor = chi2_icp_min if is_chi2_mode else tau_motion
                        inst_icp_ok = inst_is_moving and (l_post >= lo_icp_thresh) and (d_med > active_floor) and coherence_icp_ok
                    else:
                        inst_is_moving = geom_moving
                        inst_log_odds[iid_int] = 1.50 if inst_is_moving else -1.50
                        active_floor = chi2_icp_min if is_chi2_mode else tau_motion
                        inst_icp_ok = inst_is_moving and (d_med > active_floor) and coherence_icp_ok

                    is_moving[sel] = inst_is_moving
                    if inst_is_moving:
                        moving_inst_ids.append(iid_int)
                        if inst_icp_ok:
                            icp_eligible[sel] = True
                    else:
                        static_inst_ids.append(iid_int)
                else:
                    if np.any(is_moving[sel]):
                        moving_inst_ids.append(iid_int)
                    else:
                        static_inst_ids.append(iid_int)

    # Gate 1 only: dilate confirmed moving objects to sweep silhouette boundary bleed (Gate 2 untouched!)
    if moving_dilation > 0 and M_bool.ndim == 2:
        h, w = M_bool.shape[:2]
        M_mov_pix = np.zeros((h, w), dtype=bool)
        if instance_ids is not None and np.asarray(instance_ids).shape == (h, w) and kp_inst is not None:
            inst_map = np.asarray(instance_ids)
            if moving_inst_ids:
                M_mov_pix |= np.isin(inst_map, moving_inst_ids)
            uninst_mov = is_moving & (kp_inst <= 0)
            if np.any(uninst_mov):
                mp = pts[uninst_mov]
                u = np.clip(np.round(mp[:, 0]).astype(np.int64), 0, w - 1)
                v = np.clip(np.round(mp[:, 1]).astype(np.int64), 0, h - 1)
                M_mov_pix[v, u] = True
        elif np.any(is_moving):
            mp = pts[is_moving]
            u = np.clip(np.round(mp[:, 0]).astype(np.int64), 0, w - 1)
            v = np.clip(np.round(mp[:, 1]).astype(np.int64), 0, h - 1)
            M_mov_pix[v, u] = True

        if np.any(M_mov_pix):
            M_mov_dil = dilate_mask(M_mov_pix.astype(np.uint8), moving_dilation).astype(bool)
            if static_inst_ids and instance_ids is not None and np.asarray(instance_ids).shape == (h, w):
                inst_map = np.asarray(instance_ids)
                prot_core = core_map if core_map is not None else erode_instance_map(inst_map, max(1, moving_dilation // 2))
                M_mov_dil &= ~np.isin(prot_core, static_inst_ids)
            in_halo = sample_at(M_mov_dil, pts, fill_value=False).astype(bool)
            is_moving = is_moving | in_halo

    return DynamicFilterOutput(
        is_moving=is_moving,
        icp_eligible=icp_eligible,
        core_mask_kpts=core_mask_kpts,
        moving_instance_ids=moving_inst_ids,
        instance_log_odds=inst_log_odds,
        instance_coherence=inst_coherence,
    )


def build_motion_masks(
    M: np.ndarray,
    pts2d: np.ndarray,
    is_moving_kpts: np.ndarray,
    instance_ids: Optional[np.ndarray] = None,
    dilation: int = 0,
    moving_instance_ids: Optional[Sequence[int]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(M_moving, M_parked)` pixel-level masks for diagnostics & visualization.

    Args:
        M: `(H, W)` bool dynamic class mask.
        pts2d: `(N, 2)` tracked keypoint coordinates.
        is_moving_kpts: `(N,)` bool array from `filter_dynamic`.
        instance_ids: Optional `(H, W)` int32 instance ID map (`1..K`).
        dilation: Optional dilation radius `r` in px applied to `M_moving`.
        moving_instance_ids: Optional pre-validated list of moving instance IDs (avoids painting an
            adjacent parked instance whose rim was touched by `moving_dilation`).

    Returns:
        Tuple `(M_moving, M_parked)` of `(H, W)` boolean masks partitioning `M`.
    """
    M_bool = np.asarray(M, dtype=bool)
    h, w = M_bool.shape[:2]
    M_moving = np.zeros((h, w), dtype=bool)

    pts = np.asarray(pts2d, dtype=np.float64).reshape(-1, 2)
    mov = np.asarray(is_moving_kpts, dtype=bool).reshape(-1)

    if moving_instance_ids is not None and instance_ids is not None and np.asarray(instance_ids).shape == (h, w):
        inst_map = np.asarray(instance_ids)
        if len(moving_instance_ids) > 0:
            M_moving = M_bool & np.isin(inst_map, moving_instance_ids)
    elif len(pts) > 0 and np.any(mov):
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
        M_moving = dilate_mask(M_moving.astype(np.uint8), int(dilation)).astype(bool)

    M_parked = M_bool & (~M_moving)
    return M_moving, M_parked
