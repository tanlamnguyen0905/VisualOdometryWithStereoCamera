"""Per-object 6-DoF ICP Motion Compensation for Dynamic Stereo VO.

Core idea:
    Instead of discarding 30–50% of features on moving rigid vehicles (`Car / Truck / Bus`),
    estimate each moving object's per-frame rigid transformation `T_obj in SE(3)` via 6-DoF
    point-to-point ICP (Kabsch SVD + `scipy.spatial.cKDTree`), then warp its 3D landmarks into
    pseudo-static constraints for Hybrid Bundle Adjustment:
        - Forward pseudo-static warp (`t-1` landmarks -> BA frame): `X_comp = T_obj * X_{t-1}`
          so that `pi(T_{t<-t-1} * X_comp) ≈ x_t`.
        - Inverse warp (`t` dynamic cloud -> `t-1` static frame): `X_unwarped = T_obj^-1 * X_dyn`.
    Non-rigid classes (`person`, `rider`, `bicycle`, `motorcycle`) are NEVER warped; they remain
    down-weighted via `soft_weighting.py` (`w ≈ 0.5`).

Object-velocity Jacobian block `de/dv_obj`:
    For a rigid moving object with body twist `v_obj = [v_x, v_y, v_z, w_x, w_y, w_z]^T in R^6`
    over frame interval `dt`, a 3D point `P = (X, Y, Z)^T` in camera coordinates moves as:
        `dP / dv_obj = dt * [ I_3,  -[P]_x ]`   (3 x 6)
    where `[P]_x` is the skew-symmetric cross-product matrix of `P`.
    By the chain rule through pinhole projection `pi(P) = (fx * X/Z + cx, fy * Y/Z + cy)^T`:
        `dpi / dP = [ fx/Z,  0,   -fx*X/Z^2 ]`
                    `[  0,  fy/Z, -fy*Y/Z^2 ]`   (2 x 3)
    Therefore, the reprojection error `e = pi(P) - x_obs` has analytic Jacobian wrt `v_obj`:
        `de / dv_obj = (dpi / dP) @ (dP / dv_obj)`  (2 x 6)
    exposed via `object_velocity_jacobian(pts3d_cam, K, dt)`.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from semantic.segmentation import CITYSCAPES_NAME_TO_ID

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

DEFAULT_RIGID_CLASSES: tuple[str, ...] = ("car", "truck", "bus")


def _motion_comp_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the `motion_comp` sub-dict from a full YAML config or direct sub-dict."""
    if "motion_comp" in cfg and isinstance(cfg["motion_comp"], Mapping):
        return cfg["motion_comp"]
    return cfg


def get_rigid_class_ids(cfg: Mapping[str, Any]) -> set[int]:
    """Return Cityscapes trainIds allowed for rigid 6-DoF ICP motion compensation."""
    mc = _motion_comp_cfg(cfg)
    raw = mc.get("rigid_classes", DEFAULT_RIGID_CLASSES)
    ids: set[int] = set()
    for item in raw:
        if isinstance(item, (int, np.integer)):
            ids.add(int(item))
        else:
            name = str(item).lower().strip()
            if name in CITYSCAPES_NAME_TO_ID:
                ids.add(CITYSCAPES_NAME_TO_ID[name])
    return ids


def _kabsch_se3(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve exact (optionally weighted) rigid alignment `T in SE(3)` minimizing `sum w_i ||(R @ src_i + t) - dst_i||^2`.

    Args:
        src: `(M, 3)` float64 source 3D points (`M >= 3`).
        dst: `(M, 3)` float64 matched target 3D points (`M >= 3`).
        weights: Optional `(M,)` positive float64 per-correspondence weights.

    Returns:
        `(4, 4)` float64 proper rigid transformation matrix `T in SE(3)` (`det(R) == +1`).
    """
    if weights is not None and len(weights) == len(src):
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        w_sum = float(np.sum(w))
        if w_sum > 1e-12:
            w = w / w_sum
            src_mean = np.sum(src * w[:, None], axis=0)
            dst_mean = np.sum(dst * w[:, None], axis=0)
            src_c = src - src_mean
            dst_c = dst - dst_mean
            H = (src_c * w[:, None]).T @ dst_c
        else:
            src_mean = np.mean(src, axis=0)
            dst_mean = np.mean(dst, axis=0)
            src_c = src - src_mean
            dst_c = dst - dst_mean
            H = src_c.T @ dst_c
    else:
        src_mean = np.mean(src, axis=0)
        dst_mean = np.mean(dst, axis=0)
        src_c = src - src_mean
        dst_c = dst - dst_mean
        H = src_c.T @ dst_c

    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _rotation_angle_deg(R: np.ndarray) -> float:
    """Return geodesic rotation angle of `R in SO(3)` in degrees."""
    cos_val = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _rotation_tilt_deg(R: np.ndarray) -> float:
    """Return out-of-plane pitch/roll tilt angle `sqrt(theta_x^2 + theta_z^2)` in degrees.

    In KITTI `cam0` coordinates (`X` right, `Y` down, `Z` forward), planar ground-vehicle
    steering is pure yaw around `Y`; large `theta_x` (pitch) or `theta_z` (roll) over 0.1 s
    indicates a spurious ICP lever-arm rotation from stereo depth noise.
    """
    cos_val = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_val))
    if theta < 1e-8:
        rx = 0.5 * (R[2, 1] - R[1, 2])
        rz = 0.5 * (R[1, 0] - R[0, 1])
    else:
        scale = theta / (2.0 * np.sin(theta))
        rx = scale * (R[2, 1] - R[1, 2])
        rz = scale * (R[1, 0] - R[0, 1])
    return float(np.degrees(np.hypot(rx, rz)))


def _stereo_3d_variance(
    pts3d: np.ndarray,
    focal_px: float = 718.0,
    baseline_m: float = 0.54,
    sigma_d_px: float = 0.70,
    sigma_u_px: float = 0.50,
) -> np.ndarray:
    """Compute isotropic 3-D stereo triangulation variance `2*sigma_xy^2 + sigma_Z^2`."""
    z = np.maximum(0.5, np.asarray(pts3d[:, 2], dtype=np.float64))
    f = max(float(focal_px), 1.0)
    fb = max(f * float(baseline_m), 1.0)
    sigma_z = (z * z / fb) * float(sigma_d_px)
    sigma_xy = (z / f) * float(sigma_u_px)
    return 2.0 * (sigma_xy * sigma_xy) + (sigma_z * sigma_z)


def _stereo_inv_var_weights(
    pts3d: np.ndarray,
    focal_px: float = 718.0,
    baseline_m: float = 0.54,
    sigma_d_px: float = 0.70,
    sigma_u_px: float = 0.50,
) -> np.ndarray:
    """Compute inverse-variance 3-D stereo triangulation weights `w_k = 1 / (2*sigma_xy^2 + sigma_Z^2)`.

    Since stereo depth uncertainty grows as `sigma_Z = (Z^2 / (f * B)) * sigma_d` and lateral
    uncertainty as `sigma_xy = (Z / f) * sigma_u`, far points on a vehicle receive strongly
    reduced weight in Weighted Kabsch SVD, preventing depth noise from biasing `R_obj`.
    """
    var_3d = _stereo_3d_variance(
        pts3d,
        focal_px=focal_px,
        baseline_m=baseline_m,
        sigma_d_px=sigma_d_px,
        sigma_u_px=sigma_u_px,
    )
    return 1.0 / np.maximum(var_3d, 1e-6)


def icp_rigid_se3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    max_iters: int = 15,
    tol: float = 1e-5,
    max_corr_dist: float = 2.5,
    trim_ratio: float = 0.85,
    init_matched: bool = False,
    depth_weighted: bool = False,
    stereo_inv_var: bool = False,
    symmetric_stereo_icp: bool = False,
    focal_px: float = 718.0,
    baseline_m: float = 0.54,
    sigma_d_px: float = 0.70,
    sigma_u_px: float = 0.50,
) -> tuple[np.ndarray, float, bool]:
    """Estimate rigid 6-DoF transform `T in SE(3)` aligning `src_pts -> dst_pts` via ICP.

    Args:
        src_pts: `(M, 3)` float64 source 3D points (object cluster at `t-1`).
        dst_pts: `(K, 3)` float64 target 3D points (object cluster at `t`, aligned to `t-1` frame).
        max_iters: Maximum ICP iterations (`default = 15`).
        tol: Convergence threshold on mean correspondence distance change [m].
        max_corr_dist: Maximum nearest-neighbor correspondence distance [m] (`default = 2.5`).
        trim_ratio: Fraction of closest correspondences retained per iteration for outlier robustness.
        init_matched: If `True` and `len(src_pts) == len(dst_pts)`, initialize `T` with direct
            matched Kabsch SVD before nearest-neighbor refinement.

    Returns:
        Tuple `(T_obj, mean_err, converged)` where `T_obj` is `(4, 4)` float64 `SE(3)`.
    """
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 3)
    if len(src) < 3 or len(dst) < 3:
        return np.eye(4, dtype=np.float64), float("inf"), False

    src_var: Optional[np.ndarray] = None
    dst_var: Optional[np.ndarray] = None
    if stereo_inv_var:
        src_var = _stereo_3d_variance(
            src,
            focal_px=focal_px,
            baseline_m=baseline_m,
            sigma_d_px=sigma_d_px,
            sigma_u_px=sigma_u_px,
        )
        if symmetric_stereo_icp:
            dst_var = _stereo_3d_variance(
                dst,
                focal_px=focal_px,
                baseline_m=baseline_m,
                sigma_d_px=sigma_d_px,
                sigma_u_px=sigma_u_px,
            )
            if init_matched and len(src) == len(dst):
                src_weights = 1.0 / np.maximum(src_var + dst_var, 1e-6)
            else:
                src_weights = 1.0 / np.maximum(src_var, 1e-6)
        else:
            src_weights = 1.0 / np.maximum(src_var, 1e-6)
    elif depth_weighted:
        src_weights = 1.0 / np.maximum(1.0, src[:, 2] ** 2)
    else:
        src_weights = None

    T_total = np.eye(4, dtype=np.float64)
    if init_matched and len(src) == len(dst):
        # Robust trimmed Kabsch initialization on tracked 1-to-1 correspondences
        T_init = _kabsch_se3(src, dst, weights=src_weights)
        pred_init = (src @ T_init[:3, :3].T) + T_init[:3, 3]
        errs_init = np.linalg.norm(pred_init - dst, axis=1)
        if len(src) >= 5:
            keep_n = max(3, int(np.ceil(trim_ratio * len(src))))
            order = np.argsort(errs_init)[:keep_n]
            w_ord = src_weights[order] if src_weights is not None else None
            T_init = _kabsch_se3(src[order], dst[order], weights=w_ord)
            pred_init = (src @ T_init[:3, :3].T) + T_init[:3, 3]
            errs_init = np.linalg.norm(pred_init - dst, axis=1)
        T_total = T_init
        mean_err = float(np.mean(errs_init))
        if mean_err < 0.05 or max_iters <= 1:
            return T_total, mean_err, True

    tree = cKDTree(dst)
    prev_err = float("inf")
    cur_src = (src @ T_total[:3, :3].T) + T_total[:3, 3]

    for _ in range(max(1, int(max_iters))):
        dists, indices = tree.query(cur_src, k=1)
        valid = np.isfinite(dists) & (dists <= max_corr_dist)
        if int(np.sum(valid)) < 3:
            # Relax threshold once if initial displacement exceeds max_corr_dist
            order = np.argsort(dists)[: max(3, min(len(src), int(np.ceil(trim_ratio * len(src)))))]
            sel_src = cur_src[order]
            sel_dst = dst[indices[order]]
            sel_dists = dists[order]
            if src_var is not None and dst_var is not None:
                sel_w = 1.0 / np.maximum(src_var[order] + dst_var[indices[order]], 1e-6)
            else:
                sel_w = src_weights[order] if src_weights is not None else None
        else:
            v_idx = np.where(valid)[0]
            if len(v_idx) >= 5 and trim_ratio < 1.0:
                keep_n = max(3, int(np.ceil(trim_ratio * len(v_idx))))
                v_idx = v_idx[np.argsort(dists[v_idx])[:keep_n]]
            sel_src = cur_src[v_idx]
            sel_dst = dst[indices[v_idx]]
            sel_dists = dists[v_idx]
            if src_var is not None and dst_var is not None:
                sel_w = 1.0 / np.maximum(src_var[v_idx] + dst_var[indices[v_idx]], 1e-6)
            else:
                sel_w = src_weights[v_idx] if src_weights is not None else None

        dT = _kabsch_se3(sel_src, sel_dst, weights=sel_w)
        T_total = dT @ T_total
        cur_src = (src @ T_total[:3, :3].T) + T_total[:3, 3]

        mean_err = float(np.mean(sel_dists))
        if abs(prev_err - mean_err) < tol:
            return T_total, mean_err, True
        prev_err = mean_err

    return T_total, prev_err, np.isfinite(prev_err)


def estimate(
    pts3d_clusters_prev: Mapping[int, np.ndarray],
    pts3d_clusters_curr: Mapping[int, np.ndarray],
    cfg: Mapping[str, Any],
    init_matched: bool = False,
    return_stats: bool = False,
    focal_px: float = 718.0,
    baseline_m: float = 0.54,
) -> dict[int, np.ndarray] | tuple[dict[int, np.ndarray], dict[int, dict[str, float]]]:
    """Estimate per-instance 6-DoF rigid transforms `T_obj in SE(3)` via ICP.

    Args:
        pts3d_clusters_prev: Dict mapping `obj_id -> (M, 3)` 3D points at frame `t-1`.
        pts3d_clusters_curr: Dict mapping `obj_id -> (K, 3)` 3D points at frame `t` (transformed
            into the `t-1` camera frame via the static-anchor camera pose).
        cfg: Full YAML config or `motion_comp` sub-dict (`enabled`, `icp_iters`,
            `min_cluster_points`, `max_corr_dist`, `max_obj_translation_m`, `max_obj_rotation_deg`).
        init_matched: If `True`, initialize ICP with direct 1-to-1 matched Kabsch SVD when
            cluster lengths match.

    Returns:
        Dictionary `{obj_id: T_obj}` where each `T_obj` is a validated `(4, 4)` float64 `SE(3)`
        matrix mapping `X_prev -> X_curr`. Returns `{}` when `motion_comp.enabled` is `False`.
    """
    mc = _motion_comp_cfg(cfg)
    if not bool(mc.get("enabled", True)):
        return ({}, {}) if return_stats else {}

    icp_iters = int(mc.get("icp_iters", 15))
    min_pts = int(mc.get("min_cluster_points", 4))
    max_corr_dist = float(mc.get("max_corr_dist", 2.5))
    max_trans = float(mc.get("max_obj_translation_m", 4.0))
    max_rot_deg = float(mc.get("max_obj_rotation_deg", 35.0))
    max_tilt_deg = float(mc.get("max_obj_tilt_deg", 0.0))
    decouple_gate = bool(mc.get("decouple_icp_gate", False))
    max_icp_rmse = float(mc.get("max_icp_rmse_m", 0.55 if decouple_gate else float("inf")))
    min_trans = float(mc.get("min_obj_translation_m", 0.08 if decouple_gate else 0.0))
    depth_weighted = bool(mc.get("depth_weighted_icp", False))
    stereo_inv_var = bool(mc.get("stereo_inv_var_icp", False))
    symmetric_stereo_icp = bool(mc.get("symmetric_stereo_icp", False))
    sigma_d_px = float(mc.get("stereo_sigma_d_px", 0.70))
    sigma_u_px = float(mc.get("stereo_sigma_u_px", 0.50))

    transforms: dict[int, np.ndarray] = {}
    stats: dict[int, dict[str, float]] = {}
    for obj_id, prev_pts in pts3d_clusters_prev.items():
        if obj_id not in pts3d_clusters_curr:
            continue
        p_prev = np.asarray(prev_pts, dtype=np.float64).reshape(-1, 3)
        p_curr = np.asarray(pts3d_clusters_curr[obj_id], dtype=np.float64).reshape(-1, 3)
        if len(p_prev) < min_pts or len(p_curr) < min_pts:
            continue

        T_obj, mean_err, ok = icp_rigid_se3(
            src_pts=p_prev,
            dst_pts=p_curr,
            max_iters=icp_iters,
            max_corr_dist=max_corr_dist,
            init_matched=init_matched,
            depth_weighted=depth_weighted,
            stereo_inv_var=stereo_inv_var,
            symmetric_stereo_icp=symmetric_stereo_icp,
            focal_px=focal_px,
            baseline_m=baseline_m,
            sigma_d_px=sigma_d_px,
            sigma_u_px=sigma_u_px,
        )
        if not ok or not np.isfinite(mean_err) or mean_err > max_icp_rmse:
            continue

        # Physical plausibility gate (reject diverged ICP, unphysical tilt, or sub-noise static jitter)
        trans_norm = float(np.linalg.norm(T_obj[:3, 3]))
        rot_deg = _rotation_angle_deg(T_obj[:3, :3])
        tilt_ok = (max_tilt_deg <= 0.0) or (_rotation_tilt_deg(T_obj[:3, :3]) <= max_tilt_deg)
        if min_trans <= trans_norm <= max_trans and rot_deg <= max_rot_deg and tilt_ok:
            transforms[int(obj_id)] = T_obj
            stats[int(obj_id)] = {
                "mean_err": float(mean_err),
                "n_fit": float(len(p_prev)),
                "z_med": float(np.median(p_prev[:, 2])),
            }

    return (transforms, stats) if return_stats else transforms


def _rodrigues_mat(rvec: np.ndarray) -> np.ndarray:
    """Convert 3-D axis-angle vector to (3, 3) rotation matrix."""
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-10:
        rx, ry, rz = float(rvec[0]), float(rvec[1]), float(rvec[2])
        return np.array(
            [[1.0, -rz, ry], [rz, 1.0, -rx], [-ry, rx, 1.0]],
            dtype=np.float64,
        )
    k = rvec / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    K_skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K_skew + (1.0 - np.cos(theta)) * (K_skew @ K_skew)


def _obj_reproj_residual_and_jac(
    params: np.ndarray,
    p_centered: np.ndarray,
    centroid: np.ndarray,
    pts2d_curr: np.ndarray,
    R_cam: np.ndarray,
    t_cam: np.ndarray,
    K: np.ndarray,
    ur_mask: Optional[np.ndarray] = None,
    ur_obs: Optional[np.ndarray] = None,
    baseline_m: float = 0.0,
    sqrt_ur_w: float = 1.0,
    need_jac: bool = False,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute pixel-space residual (uL, vL [, uR]) and optional analytic Jacobian for object SE(3) refinement."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    rvec = params[:3]
    dt = params[3:6]

    if need_jac and cv2 is not None:
        dR, dR_dr = cv2.Rodrigues(rvec)
        dR = dR.astype(np.float64)
        if dR_dr.shape == (9, 3):
            dR_dr = dR_dr.T
    else:
        dR = _rodrigues_mat(rvec)
        dR_dr = None

    p_warped = (p_centered @ dR.T) + centroid + dt
    p_cam = (p_warped @ R_cam.T) + t_cam
    raw_z = p_cam[:, 2]
    z = np.where(raw_z > 0.1, raw_z, 0.1)
    inv_z = 1.0 / z
    u = fx * (p_cam[:, 0] * inv_z) + cx
    v = fy * (p_cam[:, 1] * inv_z) + cy
    res_lv = np.column_stack((u - pts2d_curr[:, 0], v - pts2d_curr[:, 1])).reshape(-1)

    use_stereo = (
        baseline_m > 1e-6
        and ur_mask is not None
        and ur_obs is not None
        and bool(np.any(ur_mask))
    )
    if use_stereo:
        X_ur = p_cam[ur_mask, 0] - float(baseline_m)
        inv_z_ur = inv_z[ur_mask]
        u_r = fx * (X_ur * inv_z_ur) + cx
        res_ur = (u_r - ur_obs) * sqrt_ur_w
        res = np.concatenate((res_lv, res_ur))
    else:
        res = res_lv

    if not need_jac or dR_dr is None:
        return res, None

    n = len(p_centered)
    inv_z2 = inv_z * inv_z
    dz_active = (raw_z > 0.1).astype(np.float64)

    dwx_dr = p_centered @ dR_dr[:, 0:3].T
    dwy_dr = p_centered @ dR_dr[:, 3:6].T
    dwz_dr = p_centered @ dR_dr[:, 6:9].T

    dX_dr = R_cam[0, 0] * dwx_dr + R_cam[0, 1] * dwy_dr + R_cam[0, 2] * dwz_dr
    dY_dr = R_cam[1, 0] * dwx_dr + R_cam[1, 1] * dwy_dr + R_cam[1, 2] * dwz_dr
    dZ_dr = (R_cam[2, 0] * dwx_dr + R_cam[2, 1] * dwy_dr + R_cam[2, 2] * dwz_dr) * dz_active[:, None]

    dX_dt = np.broadcast_to(R_cam[0, :], (n, 3))
    dY_dt = np.broadcast_to(R_cam[1, :], (n, 3))
    dZ_dt = np.broadcast_to(R_cam[2, :], (n, 3)) * dz_active[:, None]

    fx_iz = fx * inv_z
    fy_iz = fy * inv_z
    fx_X_iz2 = fx * p_cam[:, 0] * inv_z2
    fy_Y_iz2 = fy * p_cam[:, 1] * inv_z2

    J_lv = np.empty((2 * n, 6), dtype=np.float64)
    J_lv[0::2, 0:3] = fx_iz[:, None] * dX_dr - fx_X_iz2[:, None] * dZ_dr
    J_lv[0::2, 3:6] = fx_iz[:, None] * dX_dt - fx_X_iz2[:, None] * dZ_dt
    J_lv[1::2, 0:3] = fy_iz[:, None] * dY_dr - fy_Y_iz2[:, None] * dZ_dr
    J_lv[1::2, 3:6] = fy_iz[:, None] * dY_dt - fy_Y_iz2[:, None] * dZ_dt

    if not use_stereo:
        return res, J_lv

    fx_iz_ur = fx_iz[ur_mask]
    fx_Xr_iz2 = fx * (p_cam[ur_mask, 0] - float(baseline_m)) * inv_z2[ur_mask]
    J_ur = np.empty((int(np.sum(ur_mask)), 6), dtype=np.float64)
    J_ur[:, 0:3] = (fx_iz_ur[:, None] * dX_dr[ur_mask] - fx_Xr_iz2[:, None] * dZ_dr[ur_mask]) * sqrt_ur_w
    J_ur[:, 3:6] = (fx_iz_ur[:, None] * dX_dt[ur_mask] - fx_Xr_iz2[:, None] * dZ_dt[ur_mask]) * sqrt_ur_w
    return res, np.vstack((J_lv, J_ur))


def _refine_obj_reproj_se3(
    pts3d_prev: np.ndarray,
    pts2d_curr: np.ndarray,
    T_obj_init: np.ndarray,
    T_curr_from_t1: np.ndarray,
    K: np.ndarray,
    max_nfev: int = 15,
    u_right_curr: Optional[np.ndarray] = None,
    baseline_m: float = 0.0,
    u_right_weight: float = 1.0,
) -> np.ndarray:
    """Refine rigid object transform `T_obj` in pixel space via Huber 3D-to-2D (or stereo) least squares."""
    p_init = warp_to_pseudo_static(pts3d_prev, T_obj_init)
    R_cam = T_curr_from_t1[:3, :3]
    t_cam = T_curr_from_t1[:3, 3]
    centroid = np.mean(p_init, axis=0)
    p_centered = p_init - centroid

    ur_mask: Optional[np.ndarray] = None
    ur_obs: Optional[np.ndarray] = None
    b_val = float(baseline_m)
    sqrt_ur_w = float(np.sqrt(np.clip(float(u_right_weight), 1e-4, 10.0)))
    if b_val > 1e-6 and u_right_curr is not None and len(u_right_curr) == len(pts3d_prev):
        ur_arr = np.asarray(u_right_curr, dtype=np.float64).reshape(-1)
        m_fin = np.isfinite(ur_arr)
        if np.any(m_fin):
            ur_mask = m_fin
            ur_obs = ur_arr[m_fin]

    def _res(params: np.ndarray) -> np.ndarray:
        r_vec, _ = _obj_reproj_residual_and_jac(
            params, p_centered, centroid, pts2d_curr, R_cam, t_cam, K,
            ur_mask=ur_mask, ur_obs=ur_obs, baseline_m=b_val, sqrt_ur_w=sqrt_ur_w, need_jac=False,
        )
        return r_vec

    def _jac(params: np.ndarray) -> np.ndarray:
        _, J_mat = _obj_reproj_residual_and_jac(
            params, p_centered, centroid, pts2d_curr, R_cam, t_cam, K,
            ur_mask=ur_mask, ur_obs=ur_obs, baseline_m=b_val, sqrt_ur_w=sqrt_ur_w, need_jac=True,
        )
        assert J_mat is not None
        return J_mat

    res0 = _res(np.zeros(6, dtype=np.float64))
    cost0 = float(np.sum(res0 ** 2))
    try:
        sol = least_squares(
            _res,
            np.zeros(6, dtype=np.float64),
            jac=_jac if cv2 is not None else "2-point",
            method="trf",
            loss="huber",
            f_scale=1.5,
            max_nfev=max_nfev,
        )
    except Exception:
        return T_obj_init

    if not sol.success and sol.nfev <= 1:
        return T_obj_init
    res1 = _res(sol.x)
    if float(np.sum(res1 ** 2)) > cost0 * 1.05:
        return T_obj_init

    dR = _rodrigues_mat(sol.x[:3])
    dt = sol.x[3:6]
    T_delta = np.eye(4, dtype=np.float64)
    T_delta[:3, :3] = dR
    T_delta[:3, 3] = centroid + dt - dR @ centroid
    return T_delta @ T_obj_init


def warp_to_pseudo_static(pts3d_prev: np.ndarray, T_obj: np.ndarray) -> np.ndarray:
    """Warp `t-1` rigid object landmarks forward by `T_obj` into pseudo-static BA landmarks.

    Given `X_prev` in frame `t-1` and object motion `T_obj` (`X_curr_in_t1 = T_obj @ X_prev`),
    returns `X_comp = R_obj @ X_prev + t_obj` so that projecting `X_comp` through the ego-camera
    transform `T_{t <- t-1}` reproduces the observed pixel `x_t`.

    Args:
        pts3d_prev: `(M, 3)` float64 3D points on the moving object in frame `t-1`.
        T_obj: `(4, 4)` float64 `SE(3)` object motion matrix.

    Returns:
        `(M, 3)` float64 pseudo-static 3D landmarks.
    """
    pts = np.asarray(pts3d_prev, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(T_obj, dtype=np.float64).reshape(4, 4)
    return (pts @ T[:3, :3].T) + T[:3, 3]


def unwarp_points(pts3d_dyn: np.ndarray, T_obj: np.ndarray) -> np.ndarray:
    """Apply inverse rigid object warp `X_comp = T_obj^-1 @ X_dyn`.

    Args:
        pts3d_dyn: `(M, 3)` float64 moved 3D points.
        T_obj: `(4, 4)` float64 `SE(3)` object motion matrix.

    Returns:
        `(M, 3)` float64 unwarped 3D points.
    """
    pts = np.asarray(pts3d_dyn, dtype=np.float64).reshape(-1, 3)
    T_inv = np.linalg.inv(np.asarray(T_obj, dtype=np.float64).reshape(4, 4))
    return (pts @ T_inv[:3, :3].T) + T_inv[:3, 3]


def object_velocity_jacobian(
    pts3d_cam: np.ndarray,
    K: np.ndarray,
    dt: float = 0.1,
) -> np.ndarray:
    """Compute analytic reprojection Jacobian block `de/dv_obj` (`2N x 6`) for rigid object velocity.

    For each 3D point `P = (X, Y, Z)^T` in camera coordinates and twist `v_obj = [v, w]^T in R^6`:
        `de/dv_obj = (dpi/dP) @ (dt * [I_3, -[P]_x])`

    Args:
        pts3d_cam: `(N, 3)` float64 3D points in camera coordinates (`Z > 0`).
        K: `(3, 3)` camera intrinsic matrix.
        dt: Inter-frame time interval in seconds (`default = 0.1` for 10 Hz KITTI).

    Returns:
        `(2N, 6)` float64 Jacobian matrix stacking `[du/dv_obj; dv/dv_obj]` for each point.
    """
    pts = np.asarray(pts3d_cam, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.empty((0, 6), dtype=np.float64)

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    J = np.zeros((2 * n, 6), dtype=np.float64)

    for i, (X, Y, Z) in enumerate(pts):
        z_safe = Z if abs(Z) > 1e-6 else 1e-6
        inv_z = 1.0 / z_safe
        inv_z2 = inv_z * inv_z

        J_proj = np.array(
            [
                [fx * inv_z, 0.0, -fx * X * inv_z2],
                [0.0, fy * inv_z, -fy * Y * inv_z2],
            ],
            dtype=np.float64,
        )
        # dP / dv_obj = dt * [I_3, -[P]_x]
        neg_skew = np.array(
            [
                [0.0, Z, -Y],
                [-Z, 0.0, X],
                [Y, -X, 0.0],
            ],
            dtype=np.float64,
        )
        dP_dv = float(dt) * np.hstack((np.eye(3, dtype=np.float64), neg_skew))
        J[2 * i : 2 * i + 2, :] = J_proj @ dP_dv

    return J


def compensate_rigid_objects(
    m_pts3d_prev: np.ndarray,
    m_pts2d_curr: np.ndarray,
    m_pts3d_curr_valid: np.ndarray,
    m_has_curr_3d: np.ndarray,
    is_moving: np.ndarray,
    instance_ids_kpts: np.ndarray,
    class_ids_kpts: np.ndarray,
    T_rel_init: np.ndarray,
    cfg: Mapping[str, Any],
    base_weights: Optional[np.ndarray] = None,
    icp_eligible: Optional[np.ndarray] = None,
    core_mask_kpts: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    baseline_m: float = 0.54,
    m_u_right_curr: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Build per-instance ICP-compensated pseudo-static constraints for Hybrid BA.

    Args:
        m_pts3d_prev: `(N, 3)` matched 3D landmarks in frame `t-1` camera coordinates.
        m_pts2d_curr: `(N, 2)` matched 2D observations in frame `t`.
        m_pts3d_curr_valid: `(N, 3)` current-frame stereo 3D coordinates (valid where `m_has_curr_3d`).
        m_has_curr_3d: `(N,)` bool mask indicating correspondences with valid stereo 3D in frame `t`.
        is_moving: `(N,)` bool moving flags from 3-frame temporal filter.
        instance_ids_kpts: `(N,)` int32 instance IDs sampled at `m_pts2d_curr` (`0` = background).
        class_ids_kpts: `(N,)` int32 Cityscapes trainIds sampled at `m_pts2d_curr`.
        T_rel_init: `(4, 4)` initial camera pose `T_{t-1 -> t}` from static anchors (`X_{t-1} = T_rel_init @ X_t`).
        cfg: Full YAML configuration dict.
        base_weights: Optional `(N,)` soft weights; compensated points use `w_sem`.

    Returns:
        Dictionary containing:
            - `pts3d_comp`: `(N_c, 3)` warped pseudo-static 3D points for Hybrid BA
            - `pts2d_comp`: `(N_c, 2)` corresponding 2D observations in frame `t`
            - `weights_comp`: `(N_c,)` semantic confidence weights for compensated points
            - `comp_mask`: `(N,)` bool mask marking which correspondences were compensated
            - `transforms`: `dict[int, np.ndarray]` estimated `{instance_id: T_obj}`
    """
    n = len(m_pts3d_prev)
    empty_out = {
        "pts3d_comp": np.empty((0, 3), dtype=np.float64),
        "pts2d_comp": np.empty((0, 2), dtype=np.float64),
        "weights_comp": np.empty((0,), dtype=np.float64),
        "comp_mask": np.zeros(n, dtype=bool),
        "comp_indices": np.empty((0,), dtype=np.int64),
        "transforms": {},
    }
    mc = _motion_comp_cfg(cfg)
    if n == 0 or not bool(mc.get("enabled", True)):
        return empty_out

    rigid_ids = get_rigid_class_ids(cfg)
    min_pts = int(mc.get("min_cluster_points", 4))
    decouple_gate = bool(mc.get("decouple_icp_gate", False))
    max_icp_depth = float(mc.get("max_icp_depth_m", 28.0 if decouple_gate else float("inf")))
    prefer_core_icp = bool(mc.get("prefer_core_icp", decouple_gate))

    is_rigid = np.isin(class_ids_kpts, list(rigid_ids))
    if decouple_gate and icp_eligible is not None and len(icp_eligible) == n:
        active_mov = np.asarray(icp_eligible, dtype=bool)
    else:
        active_mov = np.asarray(is_moving, dtype=bool)
    cand = active_mov & is_rigid & (instance_ids_kpts > 0)
    if not np.any(cand):
        return empty_out

    # Transform frame-t stereo 3D points into frame-(t-1) coordinates using static-anchor T_rel_init
    T_rel = np.asarray(T_rel_init, dtype=np.float64).reshape(4, 4)
    clusters_prev: dict[int, np.ndarray] = {}
    clusters_curr_in_t1: dict[int, np.ndarray] = {}

    for uid in np.unique(instance_ids_kpts[cand]):
        inst_pair = cand & m_has_curr_3d & (instance_ids_kpts == uid)
        if int(np.sum(inst_pair)) < min_pts:
            continue
        fit_sel = inst_pair
        if prefer_core_icp and core_mask_kpts is not None and len(core_mask_kpts) == n:
            core_pair = inst_pair & np.asarray(core_mask_kpts, dtype=bool)
            if int(np.sum(core_pair)) >= min_pts:
                fit_sel = core_pair
        p_prev = m_pts3d_prev[fit_sel]
        if float(np.median(p_prev[:, 2])) > max_icp_depth:
            continue
        p_curr_t = m_pts3d_curr_valid[fit_sel]
        p_curr_t1 = (p_curr_t @ T_rel[:3, :3].T) + T_rel[:3, 3]
        clusters_prev[int(uid)] = p_prev
        clusters_curr_in_t1[int(uid)] = p_curr_t1

    if not clusters_prev:
        return empty_out

    focal_px = float(K[0, 0]) if K is not None else 718.0
    transforms, stats = estimate(
        clusters_prev,
        clusters_curr_in_t1,
        cfg,
        init_matched=True,
        return_stats=True,
        focal_px=focal_px,
        baseline_m=float(baseline_m),
    )
    if not transforms:
        return empty_out

    comp_pts3d_list: list[np.ndarray] = []
    comp_pts2d_list: list[np.ndarray] = []
    comp_w_list: list[np.ndarray] = []
    comp_idx_list: list[np.ndarray] = []
    comp_mask = np.zeros(n, dtype=bool)
    comp_weight_floor = float(mc.get("compensated_weight", 0.65))
    quality_weighted = bool(mc.get("quality_weighted_comp", False))
    cov_weighted = bool(mc.get("cov_weighted_comp", False))
    comp_weight_min = float(mc.get("comp_weight_min", 0.25))
    comp_sigma_icp = float(mc.get("comp_sigma_icp_m", 0.25))
    comp_z_ref = float(mc.get("comp_z_ref_m", 20.0))
    comp_n_ref = float(mc.get("comp_n_ref", 8.0))
    max_icp_rmse = float(mc.get("max_icp_rmse_m", 0.55 if decouple_gate else 0.55))
    reproj_gate_px = float(mc.get("comp_reproj_gate_px", 0.0))
    refine_obj_reproj = bool(mc.get("refine_obj_reproj", False))
    refine_obj_stereo = bool(mc.get("refine_obj_stereo", False))
    u_r_weight = float(cfg.get("ransac", {}).get("stereo_u_r_weight", 1.0)) if isinstance(cfg, Mapping) else 1.0
    max_trans = float(mc.get("max_obj_translation_m", 4.0))
    max_rot_deg = float(mc.get("max_obj_rotation_deg", 35.0))
    max_tilt_deg = float(mc.get("max_obj_tilt_deg", 0.0))
    min_trans = float(mc.get("min_obj_translation_m", 0.08 if decouple_gate else 0.0))

    T_curr_from_t1: Optional[np.ndarray] = None
    K_mat: Optional[np.ndarray] = None
    if (reproj_gate_px > 0.0 or refine_obj_reproj) and K is not None:
        T_curr_from_t1 = np.linalg.inv(T_rel)
        K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)

    for uid, T_obj in transforms.items():
        sel = cand & (instance_ids_kpts == uid)
        if not np.any(sel):
            continue
        sel_idx = np.where(sel)[0]
        if refine_obj_reproj and T_curr_from_t1 is not None and K_mat is not None and len(sel_idx) >= min_pts:
            ur_sub = (
                m_u_right_curr[sel_idx]
                if (refine_obj_stereo and m_u_right_curr is not None and len(m_u_right_curr) == n)
                else None
            )
            T_ref = _refine_obj_reproj_se3(
                m_pts3d_prev[sel_idx],
                m_pts2d_curr[sel_idx],
                T_obj,
                T_curr_from_t1,
                K_mat,
                u_right_curr=ur_sub,
                baseline_m=float(baseline_m) if ur_sub is not None else 0.0,
                u_right_weight=u_r_weight,
            )
            t_norm = float(np.linalg.norm(T_ref[:3, 3]))
            r_deg = _rotation_angle_deg(T_ref[:3, :3])
            tilt_ok = (max_tilt_deg <= 0.0) or (_rotation_tilt_deg(T_ref[:3, :3]) <= max_tilt_deg)
            if min_trans <= t_norm <= max_trans and r_deg <= max_rot_deg and tilt_ok:
                T_obj = T_ref
                transforms[uid] = T_ref
        warped = warp_to_pseudo_static(m_pts3d_prev[sel_idx], T_obj)
        pts2d_sub = m_pts2d_curr[sel_idx]

        if reproj_gate_px > 0.0 and T_curr_from_t1 is not None and K_mat is not None:
            pts_cam_t = (warped @ T_curr_from_t1[:3, :3].T) + T_curr_from_t1[:3, 3]
            z_t = pts_cam_t[:, 2]
            valid_z = z_t > 0.1
            reproj_ok = np.zeros(len(sel_idx), dtype=bool)
            if np.any(valid_z):
                u_t = K_mat[0, 0] * (pts_cam_t[valid_z, 0] / z_t[valid_z]) + K_mat[0, 2]
                v_t = K_mat[1, 1] * (pts_cam_t[valid_z, 1] / z_t[valid_z]) + K_mat[1, 2]
                err_px = np.hypot(u_t - pts2d_sub[valid_z, 0], v_t - pts2d_sub[valid_z, 1])
                reproj_ok[valid_z] = err_px <= reproj_gate_px
            if int(np.sum(reproj_ok)) < min_pts:
                continue
            sel_idx = sel_idx[reproj_ok]
            warped = warped[reproj_ok]
            pts2d_sub = pts2d_sub[reproj_ok]

        comp_pts3d_list.append(warped)
        comp_pts2d_list.append(pts2d_sub)
        if cov_weighted and uid in stats:
            st = stats[uid]
            icp_term = (st["mean_err"] / max(comp_sigma_icp, 1e-6)) ** 2
            z_term = (st["z_med"] / max(comp_z_ref, 1e-6)) ** 2
            q_n = float(min(1.0, st["n_fit"] / max(comp_n_ref, 1.0)))
            w_raw = comp_weight_floor * (1.0 / (1.0 + icp_term + z_term)) * q_n
            w_obj = float(np.clip(w_raw, comp_weight_min, comp_weight_floor))
            w_sub = np.full(len(sel_idx), w_obj, dtype=np.float64)
        elif quality_weighted and uid in stats:
            st = stats[uid]
            q_err = float(np.clip(1.0 - st["mean_err"] / max(max_icp_rmse, 1e-6), 0.0, 1.0))
            q_n = float(min(1.0, st["n_fit"] / 10.0))
            w_obj = comp_weight_min + (comp_weight_floor - comp_weight_min) * q_err * q_n
            w_sub = np.full(len(sel_idx), w_obj, dtype=np.float64)
        elif base_weights is not None and len(base_weights) == n:
            w_sub = np.maximum(base_weights[sel_idx], comp_weight_floor)
        else:
            w_sub = np.full(len(sel_idx), comp_weight_floor, dtype=np.float64)
        comp_w_list.append(w_sub)
        comp_idx_list.append(sel_idx.astype(np.int64))
        comp_mask[sel_idx] = True

    if not comp_pts3d_list:
        return empty_out

    return {
        "pts3d_comp": np.vstack(comp_pts3d_list),
        "pts2d_comp": np.vstack(comp_pts2d_list),
        "weights_comp": np.concatenate(comp_w_list),
        "comp_mask": comp_mask,
        "comp_indices": np.concatenate(comp_idx_list),
        "transforms": transforms,
    }
