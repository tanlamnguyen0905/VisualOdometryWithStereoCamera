"""Unit tests for Stereo VO baseline modules (FR-4..FR-9, FR-20, FR-21)."""

from __future__ import annotations

import numpy as np
import pytest

from stereo_vo.dataset import StereoCalibration
from stereo_vo.feature_extraction import extract
from stereo_vo.pose_estimation import _rodrigues_to_mat, estimate, project_points
from stereo_vo.saliency import compute_gradient_magnitude, rho, saliency_weighted_nms
from stereo_vo.stereo_matching import match_stereo
from stereo_vo.temporal_matching import match_temporal
from stereo_vo.triangulation import triangulate_stereo


def _make_dummy_calib() -> StereoCalibration:
    """Create a standard KITTI-like StereoCalibration instance (f=707.09, B=0.537m)."""
    f = 707.0912
    cx, cy = 601.8873, 183.1104
    B = 0.5371506
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    P0 = np.zeros((3, 4), dtype=np.float64)
    P0[:, :3] = K
    P1 = P0.copy()
    P1[0, 3] = -f * B
    return StereoCalibration(
        P0=P0,
        P1=P1,
        P2=None,
        P3=None,
        K=K,
        f=f,
        fy=f,
        cx=cx,
        cy=cy,
        baseline=B,
    )


def test_saliency_rho_and_spatial_variance_gain() -> None:
    """Verify FR-5: saliency sampling suppresses dense dynamic car cluster and increases static spatial variance by >=30%."""
    h, w = 376, 1241
    grad = np.full((h, w), 0.3, dtype=np.float32)
    P_dyn = np.zeros((h, w), dtype=np.float32)
    # Place a dynamic car box in the center [150:280, 550:700]
    P_dyn[150:280, 550:700] = 0.95

    cfg = {"saliency": {"alpha": 0.7, "beta": 0.3}}
    sal_map = rho(P_dyn, grad, cfg)
    assert sal_map.shape == (h, w)
    # Dynamic car region has much lower saliency than static road/building
    assert float(sal_map[200, 600]) < float(sal_map[100, 200])

    # Generate 400 keypoints clustered on the car (high raw score) + 400 spread across static road/buildings
    rng = np.random.default_rng(42)
    car_pts = np.column_stack((rng.uniform(560, 690, 400), rng.uniform(160, 270, 400)))
    car_scores = rng.uniform(80.0, 100.0, 400)

    static_pts = np.column_stack((rng.uniform(20, 1220, 400), rng.uniform(20, 350, 400)))
    static_scores = rng.uniform(20.0, 60.0, 400)

    all_pts = np.vstack((car_pts, static_pts))
    all_scores = np.concatenate((car_scores, static_scores))

    # Naive top-N selection picks almost exclusively the car cluster
    naive_idx = np.argsort(-all_scores)[:200]
    naive_var = float(np.var(all_pts[naive_idx, 0]) + np.var(all_pts[naive_idx, 1]))

    # Saliency-weighted NMS spreads keypoints across the static scene
    sal_idx = saliency_weighted_nms(all_pts, all_scores, sal_map, nfeatures=200, nms_radius=4)
    sal_var = float(np.var(all_pts[sal_idx, 0]) + np.var(all_pts[sal_idx, 1]))

    assert sal_var > 1.30 * naive_var


def test_triangulation_accuracy_and_invalid_rejection() -> None:
    """Verify FR-7: Z = f*B/d matches theoretical depth within 1% and rejects invalid disparities/depths."""
    calib = _make_dummy_calib()
    pts_l = np.array(
        [
            [601.8873, 183.1104],  # d = 10.0 -> Z = 707.0912 * 0.5371506 / 10 = 37.9814m
            [700.0, 200.0],        # d = 0.5 -> rejected (< min_disparity=1.0)
            [500.0, 150.0],        # d = 2.0 -> Z ~ 189.9m -> rejected (> max_depth=80m)
        ],
        dtype=np.float64,
    )
    disparities = np.array([10.0, 0.5, 2.0], dtype=np.float64)
    cfg = {"triangulation": {"min_disparity": 1.0, "min_depth": 0.5, "max_depth": 80.0}}

    res = triangulate_stereo(pts_l, disparities, calib, cfg)
    assert len(res["pts_3d"]) == 1
    assert np.isclose(res["depths"][0], 37.9814, rtol=1e-2)
    assert np.allclose(res["pts_3d"][0, :2], [0.0, 0.0], atol=1e-3)


def test_stereo_and_temporal_matching() -> None:
    """Verify FR-6 & FR-8: stereo epipolar/disparity matching and temporal flow matching."""
    rng = np.random.default_rng(123)
    n = 80
    pts_l = np.column_stack((rng.uniform(100, 1100, n), rng.uniform(50, 320, n)))
    true_disp = rng.uniform(8.0, 45.0, n)
    pts_r = np.column_stack((pts_l[:, 0] - true_disp, pts_l[:, 1] + rng.uniform(-0.5, 0.5, n)))
    desc = rng.integers(0, 256, size=(n, 32), dtype=np.uint8)

    cfg = {"matcher": {"ratio": 0.75, "max_epipolar_diff": 2.0}, "triangulation": {"min_disparity": 1.0}}
    st_res = match_stereo(pts_l, desc, pts_r, desc.copy(), cfg)
    assert len(st_res["idx_l"]) >= int(0.8 * n)
    assert np.allclose(st_res["disparities"], true_disp[st_res["idx_l"]], atol=1e-4)

    # Temporal matching
    calib = _make_dummy_calib()
    tri_res = triangulate_stereo(st_res["pts_l"], st_res["disparities"], calib, cfg)
    pts_curr = st_res["pts_l"][tri_res["valid_indices"]] + np.array([3.0, -1.0])
    desc_valid = desc[st_res["idx_l"][tri_res["valid_indices"]]]

    temp_res = match_temporal(
        pts3d_prev=tri_res["pts_3d"],
        kpts_prev=tri_res["pts_2d_l"],
        desc_prev=desc_valid,
        kpts_curr=pts_curr,
        desc_curr=desc_valid.copy(),
        cfg=cfg,
    )
    assert len(temp_res["pts_3d"]) >= int(0.8 * len(tri_res["pts_3d"]))


def test_pose_estimation_protected_ransac_and_hybrid_ba() -> None:
    """Verify FR-9, FR-20, FR-21: Protected init on {Road,Building,Pole} rejects moving car cluster."""
    calib = _make_dummy_calib()
    rng = np.random.default_rng(7)

    # 60 static 3D landmarks (road=0, building=2, pole=5)
    n_static = 60
    X_static = np.column_stack(
        (
            rng.uniform(-10.0, 10.0, n_static),
            rng.uniform(-3.0, 3.0, n_static),
            rng.uniform(8.0, 35.0, n_static),
        )
    )
    # True ego-camera transform T_{curr <- prev}: translation [0.1, -0.05, -1.2]m, small yaw 1.5 deg
    rvec_true = np.array([0.005, np.radians(1.5), -0.002], dtype=np.float64)
    tvec_true = np.array([0.10, -0.05, -1.20], dtype=np.float64)
    x2d_static = project_points(X_static, rvec_true, tvec_true, calib.K)

    # 40 coherent dynamic car outliers (class 'car'=13) moving with a different rigid translation
    n_dyn = 40
    X_dyn = np.column_stack(
        (
            rng.uniform(-2.0, 2.0, n_dyn),
            rng.uniform(0.0, 2.0, n_dyn),
            rng.uniform(10.0, 18.0, n_dyn),
        )
    )
    tvec_car = np.array([0.80, 0.0, -0.20], dtype=np.float64)  # Coherent moving vehicle cluster
    x2d_dyn = project_points(X_dyn, rvec_true, tvec_car, calib.K)

    pts3d_all = np.vstack((X_static, X_dyn))
    pts2d_all = np.vstack((x2d_static, x2d_dyn))
    labels = ["road"] * 30 + ["building"] * 20 + ["pole"] * 10 + ["car"] * n_dyn
    weights = np.array([0.95] * n_static + [0.30] * n_dyn, dtype=np.float64)

    cfg = {
        "ransac": {
            "iters": 500,
            "reproj_thresh": 2.0,
            "confidence": 0.999,
            "protected_classes": ["road", "building", "pole"],
        }
    }

    R_est, t_est, inliers, details = estimate(
        pts3d=pts3d_all,
        pts2d=pts2d_all,
        K=calib.K,
        W=weights,
        cfg=cfg,
        semantic_labels=labels,
        return_details=True,
    )

    assert details["success"] is True
    assert details["protected_init_used"] is True
    assert details["hessian_rank"] == 6
    assert np.isfinite(details["hessian_cond"])

    R_true = _rodrigues_to_mat(rvec_true)
    assert np.allclose(R_est, R_true, atol=1e-3)
    assert np.allclose(t_est, tvec_true, atol=1e-2)
    # Static points are accepted as inliers; coherent moving car points are rejected
    assert np.sum(inliers[:n_static]) >= 55
    assert np.sum(inliers[n_static:]) == 0


def test_pose_estimation_guards_against_degenerate_protected_subset() -> None:
    """Regression (KITTI 00 frame 203): tiny/noisy protected road patch must not collapse EPNP inliers."""
    calib = _make_dummy_calib()
    rng = np.random.default_rng(123)

    rvec_true = np.array([0.005, -0.02, 0.002], dtype=np.float64)
    tvec_true = np.array([0.05, -0.02, -0.85], dtype=np.float64)

    # 60 rich 3D static background points (vegetation/terrain -> not in protected_classes)
    X_bg = np.column_stack(
        (rng.uniform(-12.0, 12.0, 60), rng.uniform(-4.0, 4.0, 60), rng.uniform(6.0, 40.0, 60))
    )
    x_bg = project_points(X_bg, rvec_true, tvec_true, calib.K)

    # 8 coplanar road points with slight noise (below the 12-point protected minimum)
    X_road = np.column_stack(
        (rng.uniform(-2.0, 2.0, 8), np.full(8, 1.65), rng.uniform(8.0, 15.0, 8))
    )
    x_road = project_points(X_road, rvec_true, tvec_true, calib.K) + rng.normal(0.0, 0.2, (8, 2))

    pts3d = np.vstack([X_bg, X_road])
    pts2d = np.vstack([x_bg, x_road])
    labels = [8] * 60 + [0] * 8  # 8=vegetation, 0=road

    cfg = {
        "ransac": {
            "iters": 500,
            "reproj_thresh": 2.0,
            "confidence": 0.999,
            "protected_classes": ["road", "building", "pole"],
        }
    }
    R_est, t_est, inliers, details = estimate(
        pts3d=pts3d, pts2d=pts2d, K=calib.K, W=None, cfg=cfg, semantic_labels=labels, return_details=True
    )

    assert details["success"] is True
    assert int(np.sum(inliers)) >= 60
    assert details["hessian_cond"] < 1e6
    assert np.allclose(t_est, tvec_true, atol=2e-2)

