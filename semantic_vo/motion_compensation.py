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
from scipy.spatial import cKDTree

from semantic.segmentation import CITYSCAPES_NAME_TO_ID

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


def _kabsch_se3(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve exact rigid alignment `T in SE(3)` minimizing `sum ||(R @ src_i + t) - dst_i||^2`.

    Args:
        src: `(M, 3)` float64 source 3D points (`M >= 3`).
        dst: `(M, 3)` float64 matched target 3D points (`M >= 3`).

    Returns:
        `(4, 4)` float64 proper rigid transformation matrix `T in SE(3)` (`det(R) == +1`).
    """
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


def icp_rigid_se3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    max_iters: int = 15,
    tol: float = 1e-5,
    max_corr_dist: float = 2.5,
    trim_ratio: float = 0.85,
    init_matched: bool = False,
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

    T_total = np.eye(4, dtype=np.float64)
    if init_matched and len(src) == len(dst):
        # Robust trimmed Kabsch initialization on tracked 1-to-1 correspondences
        T_init = _kabsch_se3(src, dst)
        pred_init = (src @ T_init[:3, :3].T) + T_init[:3, 3]
        errs_init = np.linalg.norm(pred_init - dst, axis=1)
        if len(src) >= 5:
            keep_n = max(3, int(np.ceil(trim_ratio * len(src))))
            order = np.argsort(errs_init)[:keep_n]
            T_init = _kabsch_se3(src[order], dst[order])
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
        else:
            v_idx = np.where(valid)[0]
            if len(v_idx) >= 5 and trim_ratio < 1.0:
                keep_n = max(3, int(np.ceil(trim_ratio * len(v_idx))))
                v_idx = v_idx[np.argsort(dists[v_idx])[:keep_n]]
            sel_src = cur_src[v_idx]
            sel_dst = dst[indices[v_idx]]
            sel_dists = dists[v_idx]

        dT = _kabsch_se3(sel_src, sel_dst)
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
) -> dict[int, np.ndarray]:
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
        return {}

    icp_iters = int(mc.get("icp_iters", 15))
    min_pts = int(mc.get("min_cluster_points", 4))
    max_corr_dist = float(mc.get("max_corr_dist", 2.5))
    max_trans = float(mc.get("max_obj_translation_m", 4.0))
    max_rot_deg = float(mc.get("max_obj_rotation_deg", 35.0))
    decouple_gate = bool(mc.get("decouple_icp_gate", False))
    max_icp_rmse = float(mc.get("max_icp_rmse_m", 0.55 if decouple_gate else float("inf")))
    min_trans = float(mc.get("min_obj_translation_m", 0.08 if decouple_gate else 0.0))

    transforms: dict[int, np.ndarray] = {}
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
        )
        if not ok or not np.isfinite(mean_err) or mean_err > max_icp_rmse:
            continue

        # Physical plausibility gate (reject diverged ICP or sub-noise static jitter)
        trans_norm = float(np.linalg.norm(T_obj[:3, 3]))
        rot_deg = _rotation_angle_deg(T_obj[:3, :3])
        if min_trans <= trans_norm <= max_trans and rot_deg <= max_rot_deg:
            transforms[int(obj_id)] = T_obj

    return transforms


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

    transforms = estimate(clusters_prev, clusters_curr_in_t1, cfg, init_matched=True)
    if not transforms:
        return empty_out

    comp_pts3d_list: list[np.ndarray] = []
    comp_pts2d_list: list[np.ndarray] = []
    comp_w_list: list[np.ndarray] = []
    comp_mask = np.zeros(n, dtype=bool)
    comp_weight_floor = float(mc.get("compensated_weight", 0.65))

    for uid, T_obj in transforms.items():
        sel = cand & (instance_ids_kpts == uid)
        if not np.any(sel):
            continue
        warped = warp_to_pseudo_static(m_pts3d_prev[sel], T_obj)
        comp_pts3d_list.append(warped)
        comp_pts2d_list.append(m_pts2d_curr[sel])
        if base_weights is not None and len(base_weights) == n:
            w_sub = np.maximum(base_weights[sel], comp_weight_floor)
        else:
            w_sub = np.full(int(np.sum(sel)), comp_weight_floor, dtype=np.float64)
        comp_w_list.append(w_sub)
        comp_mask |= sel

    if not comp_pts3d_list:
        return empty_out

    return {
        "pts3d_comp": np.vstack(comp_pts3d_list),
        "pts2d_comp": np.vstack(comp_pts2d_list),
        "weights_comp": np.concatenate(comp_w_list),
        "comp_mask": comp_mask,
        "transforms": transforms,
    }
