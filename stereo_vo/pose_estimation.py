"""Pose estimation with Protected 5-Point / PnP RANSAC Init and Hybrid Bundle Adjustment.

Implements:
    -  Pose estimation initialized on protected static set {Road, Building, Pole}
    -  Mandatory geometric verification (RANSAC + robust Huber/Tukey loss)
    -  Hybrid Bundle Adjustment objective E:
          E = sum_{i in static} rho(||e_reproj(i)||^2)
            + sum_{j in comp}   w_sem(j) * rho(||e_reproj(j)||^2)

Note on Jacobian with object velocity:
    When estimating camera pose theta = (rvec, tvec) in R^6, the 2x6 reprojection Jacobian is
    J_cam = d pi(R(rvec) X + tvec) / d (rvec, tvec). If an object velocity v_obj = (omega_obj, u_obj)
    is jointly refined over frame interval dt , the warped 3D
    point is X_comp(v_obj) = exp(-[v_obj] dt) X_dyn, and the extended Jacobian block is:
        de_reproj / dv_obj = - (d pi / d X_cam) @ R_cam @ d(T_obj^-1 X_dyn) / dv_obj.
    By default, `motion_compensation.py` estimates `T_obj` via 3D-3D ICP first and passes the warped
    pseudo-static points `X_comp = T_obj^-1 * X_dyn` into `estimate()`, keeping the pose BA 6-DoF
    and real-time 

"""

from __future__ import annotations

import logging
import time
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from evaluation.diagnostics import compute_hessian_diagnostics

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Cityscapes label IDs for protected static classes {road: 0, building: 2, pole: 5}
CITYSCAPES_NAME_TO_ID: dict[str, int] = {
    "road": 0,
    "sidewalk": 1,
    "building": 2,
    "wall": 3,
    "fence": 4,
    "pole": 5,
    "traffic light": 6,
    "traffic sign": 7,
    "vegetation": 8,
    "terrain": 9,
    "sky": 10,
    "person": 11,
    "rider": 12,
    "car": 13,
    "truck": 14,
    "bus": 15,
    "train": 16,
    "motorcycle": 17,
    "bicycle": 18,
}


def _rodrigues_to_mat(rvec: np.ndarray) -> np.ndarray:
    """Convert a 3-vector axis-angle `rvec` into a `3x3` rotation matrix `R in SO(3)`."""
    r = np.asarray(rvec, dtype=np.float64).reshape(3)
    if cv2 is not None:
        R, _ = cv2.Rodrigues(r)
        return R.astype(np.float64)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = r / theta
    K_cross = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K_cross + (1.0 - np.cos(theta)) * (K_cross @ K_cross)


def _mat_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert a `3x3` rotation matrix `R in SO(3)` into a 3-vector axis-angle `rvec`."""
    R_mat = np.asarray(R, dtype=np.float64).reshape(3, 3)
    if cv2 is not None:
        rvec, _ = cv2.Rodrigues(R_mat)
        return rvec.reshape(3).astype(np.float64)
    trace_val = np.clip((np.trace(R_mat) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(trace_val))
    if theta < 1e-12:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [R_mat[2, 1] - R_mat[1, 2], R_mat[0, 2] - R_mat[2, 0], R_mat[1, 0] - R_mat[0, 1]],
        dtype=np.float64,
    ) / (2.0 * np.sin(theta))
    return axis * theta


def project_points(pts3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project 3D points `X` into 2D pixel coordinates `pi(R X + t)` using intrinsics `K`.

    Args:
        pts3d: `(N, 3)` 3D points in previous camera frame.
        rvec: `(3,)` axis-angle rotation vector (`T_{curr <- prev}`).
        tvec: `(3,)` translation vector (`T_{curr <- prev}`).
        K: `(3, 3)` camera intrinsic matrix.

    Returns:
        `(N, 2)` float64 projected pixel coordinates `(u, v)`.
    """
    R = _rodrigues_to_mat(rvec)
    t = np.asarray(tvec, dtype=np.float64).reshape(1, 3)
    X_cam = ( np.asarray(pts3d, dtype=np.float64) @ R.T ) + t
    z = np.where(np.abs(X_cam[:, 2:3]) > 1e-6, X_cam[:, 2:3], 1e-6)
    x_norm = X_cam[:, :2] / z
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = fx * x_norm[:, 0] + cx
    v = fy * x_norm[:, 1] + cy
    return np.column_stack((u, v))


def _solve_pnp_ransac(
    pts3d: np.ndarray,
    pts2d: np.ndarray,
    K: np.ndarray,
    iters: int,
    reproj_thresh: float,
    confidence: float,
    rvec_init: Optional[np.ndarray] = None,
    tvec_init: Optional[np.ndarray] = None,
) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Run PnP + RANSAC using OpenCV `solvePnPRansac` (with SVD/LM fallback if cv2 unavailable)."""
    n = len(pts3d)
    if n < 4:
        return False, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), np.zeros(n, dtype=bool)

    if cv2 is not None:
        use_guess = rvec_init is not None and tvec_init is not None
        r_in = np.asarray(rvec_init, dtype=np.float64).reshape(3, 1) if use_guess else np.zeros((3, 1), dtype=np.float64)
        t_in = np.asarray(tvec_init, dtype=np.float64).reshape(3, 1) if use_guess else np.zeros((3, 1), dtype=np.float64)
        flag = cv2.SOLVEPNP_ITERATIVE if use_guess else cv2.SOLVEPNP_EPNP
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                objectPoints=pts3d.astype(np.float64),
                imagePoints=pts2d.astype(np.float64),
                cameraMatrix=K.astype(np.float64),
                distCoeffs=None,
                rvec=r_in,
                tvec=t_in,
                useExtrinsicGuess=use_guess,
                iterationsCount=int(iters),
                reprojectionError=float(reproj_thresh),
                confidence=float(confidence),
                flags=flag,
            )
        except cv2.error as exc:
            logger.warning(
                "_solve_pnp_ransac: OpenCV solvePnPRansac failed (n=%d, flag=%s, use_guess=%s): %s",
                n,
                flag,
                use_guess,
                exc,
            )
            ok, rvec, tvec, inliers = False, r_in, t_in, None

        if not ok or inliers is None or len(inliers) == 0:
            return False, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), np.zeros(n, dtype=bool)

        inlier_mask = np.zeros(n, dtype=bool)
        inlier_mask[inliers.reshape(-1)] = True
        return True, rvec.reshape(3).astype(np.float64), tvec.reshape(3).astype(np.float64), inlier_mask

    # Pure SciPy LM fallback when cv2 is not installed
    r0 = np.zeros(3, dtype=np.float64) if rvec_init is None else np.asarray(rvec_init, dtype=np.float64).reshape(3)
    t0 = np.zeros(3, dtype=np.float64) if tvec_init is None else np.asarray(tvec_init, dtype=np.float64).reshape(3)
    x0 = np.concatenate((r0, t0))

    def _res_fn(params: np.ndarray) -> np.ndarray:
        proj = project_points(pts3d, params[:3], params[3:6], K)
        return (proj - pts2d).reshape(-1)

    sol = least_squares(_res_fn, x0, method="trf", loss="cauchy", f_scale=reproj_thresh, max_nfev=200)
    proj_final = project_points(pts3d, sol.x[:3], sol.x[3:6], K)
    errs = np.linalg.norm(proj_final - pts2d, axis=1)
    inlier_mask = errs <= reproj_thresh
    if np.sum(inlier_mask) < 4:
        inlier_mask = errs <= np.percentile(errs, 75)
    return True, sol.x[:3], sol.x[3:6], inlier_mask


def refine_hybrid_ba(
    pts3d_static: np.ndarray,
    pts2d_static: np.ndarray,
    K: np.ndarray,
    rvec_init: np.ndarray,
    tvec_init: np.ndarray,
    weights_static: Optional[np.ndarray] = None,
    pts3d_comp: Optional[np.ndarray] = None,
    pts2d_comp: Optional[np.ndarray] = None,
    weights_comp: Optional[np.ndarray] = None,
    f_scale: float = 1.0,
    u_right_static: Optional[np.ndarray] = None,
    u_right_comp: Optional[np.ndarray] = None,
    baseline: float = 0.0,
    u_right_weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Minimize the 2-view Motion-Only (Pose-Only) Hybrid BA objective `E` via Levenberg-Marquardt.

    Refines the 6-DoF relative camera pose `(rvec, tvec)` against fixed reference 3D landmarks:
        `E = sum_{i in static} w_i * rho_Huber(||e_reproj(i)||^2)
           + sum_{j in comp}   w_sem(j) * rho_Huber(||e_reproj(j)||^2)`

    Args:
        pts3d_static: `(N_s, 3)` inlier static 3D landmarks.
        pts2d_static: `(N_s, 2)` inlier static 2D observations.
        K: `(3, 3)` intrinsic matrix.
        rvec_init: `(3,)` initial rotation vector from RANSAC.
        tvec_init: `(3,)` initial translation vector from RANSAC.
        weights_static: Optional `(N_s,)` soft weights `w_i in (0, 1]`.
        pts3d_comp: Optional `(N_c, 3)` ICP-warped pseudo-static 3D points `X_comp = T_obj^-1 X_dyn`.
        pts2d_comp: Optional `(N_c, 2)` 2D observations for compensated points.
        weights_comp: Optional `(N_c,)` semantic confidence weights `w_sem(j)`.
        f_scale: Huber loss inlier scale in pixels (`default = 1.0`).

    Returns:
        Tuple `(rvec_opt, tvec_opt, diagnostics_dict)` where `diagnostics_dict` contains
        `hessian_cond`, `hessian_rank`, and `final_cost`.
    """
    n_s = len(pts3d_static)
    if n_s < 4:
        return rvec_init, tvec_init, {"hessian_cond": float("inf"), "hessian_rank": 0, "final_cost": 0.0}

    if weights_static is not None and len(weights_static) == n_s:
        sqrt_w_s = np.sqrt(np.clip(np.asarray(weights_static, dtype=np.float64), 1e-4, 1.0)).reshape(-1, 1)
    else:
        sqrt_w_s = np.ones((n_s, 1), dtype=np.float64)

    has_comp = (
        pts3d_comp is not None
        and pts2d_comp is not None
        and len(pts3d_comp) > 0
        and len(pts3d_comp) == len(pts2d_comp)
    )
    if has_comp:
        p3d_c = np.asarray(pts3d_comp, dtype=np.float64)
        p2d_c = np.asarray(pts2d_comp, dtype=np.float64)
        if weights_comp is not None and len(weights_comp) == len(p3d_c):
            sqrt_w_c = np.sqrt(np.clip(np.asarray(weights_comp, dtype=np.float64), 1e-4, 1.0)).reshape(-1, 1)
        else:
            sqrt_w_c = np.full((len(p3d_c), 1), np.sqrt(0.3), dtype=np.float64)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    b_stereo = float(baseline)
    sqrt_ur_scale = float(np.sqrt(np.clip(float(u_right_weight), 1e-4, 10.0)))
    use_stereo_s = (
        b_stereo > 1e-6
        and u_right_static is not None
        and len(u_right_static) == n_s
    )
    if use_stereo_s:
        ur_s_arr = np.asarray(u_right_static, dtype=np.float64).reshape(-1)
        ur_s_mask = np.isfinite(ur_s_arr)
        use_stereo_s = bool(np.any(ur_s_mask))
        if use_stereo_s:
            pts3d_s_ur = pts3d_static[ur_s_mask]
            ur_s_obs = ur_s_arr[ur_s_mask]
            sqrt_w_s_ur = sqrt_w_s[ur_s_mask, 0] * sqrt_ur_scale

    use_stereo_c = (
        has_comp
        and b_stereo > 1e-6
        and u_right_comp is not None
        and len(u_right_comp) == len(p3d_c)
    )
    if use_stereo_c:
        ur_c_arr = np.asarray(u_right_comp, dtype=np.float64).reshape(-1)
        ur_c_mask = np.isfinite(ur_c_arr)
        use_stereo_c = bool(np.any(ur_c_mask))
        if use_stereo_c:
            pts3d_c_ur = p3d_c[ur_c_mask]
            ur_c_obs = ur_c_arr[ur_c_mask]
            sqrt_w_c_ur = sqrt_w_c[ur_c_mask, 0] * sqrt_ur_scale

    def _project_fast(pts3d: np.ndarray, R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_cam = (pts3d @ R.T) + t.reshape(1, 3)
        z = np.where(np.abs(X_cam[:, 2:3]) > 1e-6, X_cam[:, 2:3], 1e-6)
        u = fx * (X_cam[:, 0:1] / z) + cx
        v = fy * (X_cam[:, 1:2] / z) + cy
        return np.hstack((u, v)), X_cam

    def _project_ur_fast(pts3d: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        X_cam = (pts3d @ R.T) + t.reshape(1, 3)
        z = np.where(np.abs(X_cam[:, 2]) > 1e-6, X_cam[:, 2], 1e-6)
        return fx * ((X_cam[:, 0] - b_stereo) / z) + cx

    def _residual_vector(params: np.ndarray) -> np.ndarray:
        R_p = _rodrigues_to_mat(params[:3])
        tvec_p = params[3:6]
        proj_s, _ = _project_fast(pts3d_static, R_p, tvec_p)
        parts = [((proj_s - pts2d_static) * sqrt_w_s).reshape(-1)]
        if use_stereo_s:
            ur_pred = _project_ur_fast(pts3d_s_ur, R_p, tvec_p)
            parts.append((ur_pred - ur_s_obs) * sqrt_w_s_ur)
        if has_comp:
            proj_c, _ = _project_fast(p3d_c, R_p, tvec_p)
            parts.append(((proj_c - p2d_c) * sqrt_w_c).reshape(-1))
            if use_stereo_c:
                ur_c_pred = _project_ur_fast(pts3d_c_ur, R_p, tvec_p)
                parts.append((ur_c_pred - ur_c_obs) * sqrt_w_c_ur)
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _proj_ur_jacobian(
        pts3d: np.ndarray,
        R_p: np.ndarray,
        tvec_p: np.ndarray,
        dR_dr: np.ndarray,
        sqrt_w_1d: np.ndarray,
    ) -> np.ndarray:
        """Exact analytic M x 6 Jacobian of right-camera horizontal projection `u_R = fx*(X-B)/Z + cx`."""
        X_cam = (pts3d @ R_p.T) + tvec_p.reshape(1, 3)
        X_r = X_cam[:, 0] - b_stereo
        Z = np.where(np.abs(X_cam[:, 2]) > 1e-6, X_cam[:, 2], 1e-6)
        inv_z = 1.0 / Z
        inv_z2 = inv_z * inv_z
        dX_dr = pts3d @ dR_dr[:, 0:3].T
        dZ_dr = pts3d @ dR_dr[:, 6:9].T
        fx_iz = fx * inv_z
        fx_Xr_iz2 = fx * X_r * inv_z2
        J_ur = np.empty((len(pts3d), 6), dtype=np.float64)
        J_ur[:, 0:3] = (fx_iz[:, None] * dX_dr - fx_Xr_iz2[:, None] * dZ_dr) * sqrt_w_1d[:, None]
        J_ur[:, 3] = fx_iz * sqrt_w_1d
        J_ur[:, 4] = 0.0
        J_ur[:, 5] = -fx_Xr_iz2 * sqrt_w_1d
        return J_ur

    def _proj_jacobian(
        pts3d: np.ndarray,
        R_p: np.ndarray,
        tvec_p: np.ndarray,
        dR_dr: np.ndarray,
        sqrt_w: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact analytic 2N x 6 Jacobian of weighted pinhole projection w.r.t. (rvec, tvec)."""
        X_cam = (pts3d @ R_p.T) + tvec_p.reshape(1, 3)
        X = X_cam[:, 0]
        Y = X_cam[:, 1]
        Z = np.where(np.abs(X_cam[:, 2]) > 1e-6, X_cam[:, 2], 1e-6)
        inv_z = 1.0 / Z
        inv_z2 = inv_z * inv_z

        # d(X_cam) / drvec using OpenCV Rodrigues Jacobian (3 x 9 row-major: [dR00..dR22]/dr)
        dX_dr = pts3d @ dR_dr[:, 0:3].T  # (N, 3)
        dY_dr = pts3d @ dR_dr[:, 3:6].T  # (N, 3)
        dZ_dr = pts3d @ dR_dr[:, 6:9].T  # (N, 3)

        fx_iz = fx * inv_z
        fy_iz = fy * inv_z
        fx_X_iz2 = fx * X * inv_z2
        fy_Y_iz2 = fy * Y * inv_z2

        w = sqrt_w.reshape(-1)
        J = np.empty((2 * len(pts3d), 6), dtype=np.float64)
        # u-rows (even)
        J[0::2, 0:3] = (fx_iz[:, None] * dX_dr - fx_X_iz2[:, None] * dZ_dr) * w[:, None]
        J[0::2, 3] = fx_iz * w
        J[0::2, 4] = 0.0
        J[0::2, 5] = -fx_X_iz2 * w
        # v-rows (odd)
        J[1::2, 0:3] = (fy_iz[:, None] * dY_dr - fy_Y_iz2[:, None] * dZ_dr) * w[:, None]
        J[1::2, 3] = 0.0
        J[1::2, 4] = fy_iz * w
        J[1::2, 5] = -fy_Y_iz2 * w
        return J, dZ_dr

    def _jacobian_matrix(params: np.ndarray) -> np.ndarray:
        rvec_p = params[:3]
        tvec_p = params[3:6]
        R_p, dR_dr = cv2.Rodrigues(rvec_p)
        if dR_dr.shape == (9, 3):
            dR_dr = dR_dr.T
        J_s, _ = _proj_jacobian(pts3d_static, R_p, tvec_p, dR_dr, sqrt_w_s)
        blocks = [J_s]
        if use_stereo_s:
            blocks.append(_proj_ur_jacobian(pts3d_s_ur, R_p, tvec_p, dR_dr, sqrt_w_s_ur))
        if has_comp:
            J_c, _ = _proj_jacobian(p3d_c, R_p, tvec_p, dR_dr, sqrt_w_c)
            blocks.append(J_c)
            if use_stereo_c:
                blocks.append(_proj_ur_jacobian(pts3d_c_ur, R_p, tvec_p, dR_dr, sqrt_w_c_ur))
        return blocks[0] if len(blocks) == 1 else np.vstack(blocks)

    x0 = np.concatenate((np.asarray(rvec_init, dtype=np.float64).reshape(3), np.asarray(tvec_init, dtype=np.float64).reshape(3)))
    sol = least_squares(
        _residual_vector,
        x0,
        jac=_jacobian_matrix if cv2 is not None else "2-point",
        method="trf",
        loss="huber",
        f_scale=float(f_scale),
        max_nfev=50,
    )

    hess_diag = compute_hessian_diagnostics(sol.jac)
    hess_diag["final_cost"] = float(sol.cost)
    return sol.x[:3].astype(np.float64), sol.x[3:6].astype(np.float64), hess_diag


def estimate(
    pts3d: np.ndarray,
    pts2d: np.ndarray,
    K: np.ndarray,
    W: Optional[np.ndarray],
    cfg: Mapping[str, Any],
    semantic_labels: Optional[Sequence[int | str] | np.ndarray] = None,
    compensated_pts3d: Optional[np.ndarray] = None,
    compensated_pts2d: Optional[np.ndarray] = None,
    compensated_weights: Optional[np.ndarray] = None,
    return_details: bool = False,
    refine_ba: bool = True,
    u_right_obs: Optional[np.ndarray] = None,
    compensated_u_right: Optional[np.ndarray] = None,
    baseline: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Estimate relative camera pose `(R, t)` via Protected RANSAC Init + Hybrid BA.

    Contract:
        `pose_estimation.estimate(pts3d, pts2d, K, W, cfg) -> (R, t, inliers)`

    Note on convention:
        - `(R, t)` transforms 3D landmarks from frame `t-1` to frame `t`: `X_t = R @ X_{t-1} + t`.
        - Relative camera motion in world frame (`T_{t-1 -> t}`) is the inverse `pose_4x4 = T_{curr<-prev}^-1`,
          so global trajectory accumulates via `T_global(t) = T_global(t-1) @ pose_4x4`.

    Args:
        pts3d: `(N, 3)` 3D landmarks in frame `t-1` camera coordinates.
        pts2d: `(N, 2)` matched 2D observations in frame `t`.
        K: `(3, 3)` camera intrinsic matrix.
        W: Optional `(N,)` diagonal soft weights `w_i in [0, 1]` (or `(N, N)` diagonal matrix).
        cfg: Full YAML configuration dict or `ransac` sub-dict.
        semantic_labels: Optional `(N,)` per-correspondence class IDs (Cityscapes `0..18`) or class names
            used for Protected 5-point/PnP RANSAC initialization on `{road, building, pole}`.
        compensated_pts3d: Optional `(N_c, 3)` ICP-warped dynamic 3D points.
        compensated_pts2d: Optional `(N_c, 2)` 2D observations for compensated points.
        compensated_weights: Optional `(N_c,)` soft weights for compensated points.
        return_details: If True, return a 4th dict containing `pose_4x4`, `hessian_cond`, `hessian_rank`,
            `protected_init_used`, and `reproj_errors`.

    Returns:
        `(R, t, inliers)` (or `(R, t, inliers, details)` when `return_details=True`), where:
            - `R`: `(3, 3)` float64 rotation matrix (`T_{curr <- prev}`)
            - `t`: `(3,)` float64 translation vector (`T_{curr <- prev}`)
            - `inliers`: `(N,)` boolean mask of accepted inliers
    """
    p3d = np.asarray(pts3d, dtype=np.float64)
    p2d = np.asarray(pts2d, dtype=np.float64)
    n = len(p3d)

    ransac_cfg = cfg.get("ransac", cfg) if isinstance(cfg, Mapping) else {}
    motion_cfg = cfg.get("motion_comp", {}) if isinstance(cfg, Mapping) else {}

    iters = int(ransac_cfg.get("iters", 1000))
    reproj_thresh = float(ransac_cfg.get("reproj_thresh", 2.0))
    confidence = float(ransac_cfg.get("confidence", 0.999))
    protected_names = [str(c).lower() for c in ransac_cfg.get("protected_classes", ["road", "building", "pole"])]
    protected_ids = {CITYSCAPES_NAME_TO_ID[name] for name in protected_names if name in CITYSCAPES_NAME_TO_ID}

    if n < 4:
        R_id = np.eye(3, dtype=np.float64)
        t_zero = np.zeros(3, dtype=np.float64)
        inliers_empty = np.zeros(n, dtype=bool)
        details = {
            "pose_4x4": np.eye(4, dtype=np.float64),
            "hessian_cond": float("inf"),
            "hessian_rank": 0,
            "protected_init_used": False,
            "success": False,
        }
        return (R_id, t_zero, inliers_empty, details) if return_details else (R_id, t_zero, inliers_empty)

    # Extract 1-D weight vector from W if provided
    weights_1d: Optional[np.ndarray] = None
    if W is not None:
        w_arr = np.asarray(W, dtype=np.float64)
        if w_arr.ndim == 2 and w_arr.shape[0] == w_arr.shape[1]:
            weights_1d = np.diag(w_arr)
        else:
            weights_1d = w_arr.reshape(-1)

    # Optional Protected RANSAC initialization on explicit background classes {Road, Building, Pole}.
    # Note: With COCO instance-segmentation weights (`yolov8s-seg.pt`), background pixels carry
    # `IGNORE_LABEL = 255`, so Stage-1 background protection is enforced upstream via complement
    # dynamic-mask gating (`~M`, `static_cand = ~on_dyn_kpts` in `pipeline.py`), and this class-subset
    # pass activates only when dense semantic/panoptic Cityscapes labels (`0, 2, 5`) are provided.
    t_ransac_start = time.perf_counter()
    protected_init_used = False
    prot_mask = np.zeros(n, dtype=bool)
    r_prot_cand: Optional[np.ndarray] = None
    t_prot_cand: Optional[np.ndarray] = None
    inl_prot_all: Optional[np.ndarray] = None
    n_prot_support = 0

    if semantic_labels is not None and len(semantic_labels) == n:
        lbl_arr = np.asarray(semantic_labels)
        if np.issubdtype(lbl_arr.dtype, np.integer):
            prot_mask = np.isin(lbl_arr, list(protected_ids))
        else:
            for idx, lbl in enumerate(semantic_labels):
                if isinstance(lbl, (int, np.integer)) and int(lbl) in protected_ids:
                    prot_mask[idx] = True
                elif isinstance(lbl, str) and lbl.lower().strip() in protected_names:
                    prot_mask[idx] = True

        if int(np.sum(prot_mask)) >= 12:
            ok_prot, r_prot, t_prot, inl_prot = _solve_pnp_ransac(
                pts3d=p3d[prot_mask],
                pts2d=p2d[prot_mask],
                K=K,
                iters=iters,
                reproj_thresh=reproj_thresh,
                confidence=confidence,
            )
            if ok_prot and int(np.sum(inl_prot)) >= 8:
                proj_prot = project_points(p3d, r_prot, t_prot, K)
                errs_prot = np.linalg.norm(proj_prot - p2d, axis=1)
                cand_inliers = np.isfinite(errs_prot) & (errs_prot <= reproj_thresh)
                if int(np.sum(cand_inliers)) >= 8:
                    r_prot_cand = r_prot
                    t_prot_cand = t_prot
                    inl_prot_all = cand_inliers
                    n_prot_support = int(np.sum(cand_inliers & prot_mask))

    # Full global EPNP RANSAC across all candidate correspondences (never replace RANSAC)
    ok_epnp, r_epnp, t_epnp, inl_epnp = _solve_pnp_ransac(
        pts3d=p3d,
        pts2d=p2d,
        K=K,
        iters=iters,
        reproj_thresh=reproj_thresh,
        confidence=confidence,
    )

    # Select between Protected Init and Global EPNP:
    # - Prefer Protected Init when it defeats a dynamic-cluster hijack (higher protected static support)
    #   or achieves comparable/better global inlier consensus without coplanar collapse.
    # - Reject Protected Init if it suffers coplanar degeneracy (total inliers collapse vs. EPNP).
    ok = ok_epnp
    rvec = r_epnp
    tvec = t_epnp
    inlier_mask = inl_epnp

    if r_prot_cand is not None and t_prot_cand is not None and inl_prot_all is not None:
        n_all_prot = int(np.sum(inl_prot_all))
        n_all_epnp = int(np.sum(inl_epnp)) if ok_epnp else 0
        n_prot_in_epnp = int(np.sum(inl_epnp & prot_mask)) if ok_epnp else 0

        epnp_hijacked_by_dynamic = n_prot_support > int(max(8, 1.25 * n_prot_in_epnp))
        prot_is_healthy = (not ok_epnp) or (n_all_prot >= int(0.85 * n_all_epnp))

        if epnp_hijacked_by_dynamic or prot_is_healthy:
            ok = True
            rvec = r_prot_cand
            tvec = t_prot_cand
            inlier_mask = inl_prot_all
            protected_init_used = True

    t_ransac_ms = (time.perf_counter() - t_ransac_start) * 1000.0

    if not ok or int(np.sum(inlier_mask)) < 4:
        R_id = np.eye(3, dtype=np.float64)
        t_zero = np.zeros(3, dtype=np.float64)
        inliers_empty = np.zeros(n, dtype=bool)
        details = {
            "pose_4x4": np.eye(4, dtype=np.float64),
            "hessian_cond": float("inf"),
            "hessian_rank": 0,
            "protected_init_used": protected_init_used,
            "t_ransac_ms": t_ransac_ms,
            "t_ba_ms": 0.0,
            "success": False,
        }
        return (R_id, t_zero, inliers_empty, details) if return_details else (R_id, t_zero, inliers_empty)

    # Motion-only (pose-only) Hybrid BA refinement on RANSAC inliers (+ optional compensated objects)
    w_inliers = weights_1d[inlier_mask] if weights_1d is not None else None

    comp_enabled = bool(motion_cfg.get("enabled", True)) if isinstance(motion_cfg, Mapping) else True
    c_p3d = compensated_pts3d if comp_enabled else None
    c_p2d = compensated_pts2d if comp_enabled else None
    c_w = compensated_weights if comp_enabled else None

    stereo_ba_on = bool(ransac_cfg.get("stereo_ba", False)) and float(baseline) > 1e-6
    u_r_thresh = float(ransac_cfg.get("stereo_u_r_thresh_px", 0.0))
    u_r_weight = float(ransac_cfg.get("stereo_u_r_weight", 1.0))
    ur_inliers = (
        np.asarray(u_right_obs, dtype=np.float64).reshape(-1)[inlier_mask].copy()
        if (stereo_ba_on and u_right_obs is not None and len(u_right_obs) == n)
        else None
    )
    c_ur = (
        np.asarray(compensated_u_right, dtype=np.float64).reshape(-1).copy()
        if (stereo_ba_on and comp_enabled and compensated_u_right is not None)
        else None
    )

    if stereo_ba_on and u_r_thresh > 0.0:
        R_g = _rodrigues_to_mat(rvec)
        t_g = tvec.reshape(1, 3)
        fx_g, cx_g = float(K[0, 0]), float(K[0, 2])
        b_g = float(baseline)
        if ur_inliers is not None:
            X_s = (p3d[inlier_mask] @ R_g.T) + t_g
            z_s = X_s[:, 2]
            ok_s = np.isfinite(ur_inliers) & (z_s > 0.1)
            if np.any(ok_s):
                ur_pred_s = fx_g * ((X_s[ok_s, 0] - b_g) / z_s[ok_s]) + cx_g
                bad_sub = np.abs(ur_pred_s - ur_inliers[ok_s]) > u_r_thresh
                bad_idx = np.where(ok_s)[0][bad_sub]
                ur_inliers[bad_idx] = np.nan
            ur_inliers[z_s <= 0.1] = np.nan
        if c_ur is not None and c_p3d is not None and len(c_ur) == len(c_p3d):
            X_c = (np.asarray(c_p3d, dtype=np.float64) @ R_g.T) + t_g
            z_c = X_c[:, 2]
            ok_c = np.isfinite(c_ur) & (z_c > 0.1)
            if np.any(ok_c):
                ur_pred_c = fx_g * ((X_c[ok_c, 0] - b_g) / z_c[ok_c]) + cx_g
                bad_sub_c = np.abs(ur_pred_c - c_ur[ok_c]) > u_r_thresh
                bad_idx_c = np.where(ok_c)[0][bad_sub_c]
                c_ur[bad_idx_c] = np.nan
            c_ur[z_c <= 0.1] = np.nan

    if refine_ba:
        t_ba_start = time.perf_counter()
        rvec_opt, tvec_opt, ba_diag = refine_hybrid_ba(
            pts3d_static=p3d[inlier_mask],
            pts2d_static=p2d[inlier_mask],
            K=K,
            rvec_init=rvec,
            tvec_init=tvec,
            weights_static=w_inliers,
            pts3d_comp=c_p3d,
            pts2d_comp=c_p2d,
            weights_comp=c_w,
            u_right_static=ur_inliers,
            u_right_comp=c_ur,
            baseline=float(baseline) if stereo_ba_on else 0.0,
            u_right_weight=u_r_weight,
        )
        t_ba_ms = (time.perf_counter() - t_ba_start) * 1000.0
    else:
        rvec_opt = rvec
        tvec_opt = tvec
        ba_diag = {"hessian_cond": 1.0, "hessian_rank": 6, "final_cost": 0.0}
        t_ba_ms = 0.0

    # Recompute final inliers after Hybrid BA refinement
    proj_all = project_points(p3d, rvec_opt, tvec_opt, K)
    reproj_errors = np.linalg.norm(proj_all - p2d, axis=1)
    final_inliers = reproj_errors <= reproj_thresh
    if int(np.sum(final_inliers)) < 4:
        final_inliers = inlier_mask

    R_opt = _rodrigues_to_mat(rvec_opt)
    t_opt = tvec_opt.reshape(3)

    # Relative camera motion T_{prev -> curr} = (T_{curr <- prev})^-1
    T_curr_from_prev = np.eye(4, dtype=np.float64)
    T_curr_from_prev[:3, :3] = R_opt
    T_curr_from_prev[:3, 3] = t_opt
    pose_4x4 = np.linalg.inv(T_curr_from_prev)

    if return_details:
        details = {
            "pose_4x4": pose_4x4,
            "T_curr_from_prev": T_curr_from_prev,
            "hessian_cond": ba_diag["hessian_cond"],
            "hessian_rank": ba_diag["hessian_rank"],
            "final_cost": ba_diag["final_cost"],
            "protected_init_used": protected_init_used,
            "reproj_errors": reproj_errors,
            "t_ransac_ms": t_ransac_ms,
            "t_ba_ms": t_ba_ms,
            "success": True,
        }
        return R_opt, t_opt, final_inliers, details

    return R_opt, t_opt, final_inliers

