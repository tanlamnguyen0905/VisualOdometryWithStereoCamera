"""Unit & integration tests for Semantic VO Phase 4 modules (FR-14, FR-15, IR-4).

Verifies:
- FR-14 (`semantic/temporal_filter.py`): 3-frame reprojection residuals, parked vs. moving
  classification (0% false moving on parked car, >80% flagged on moving car), instance median voting.
- FR-15 (`semantic_vo/hard_filter.py`): selective `hard_temporal` (M2) vs. blind `mask_only`
  (M2-mask) filtering, 100-point acceptance test, and dilation `r = 0, 2` px neighbour removal.
- End-to-end `StereoVOPipeline` verification comparing `M2-mask` vs. `M2` on a parked-car scene.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from main import load_config
from semantic.segmentation import CITYSCAPES_NAME_TO_ID, SegmentationResult
from semantic.temporal_filter import (
    build_motion_masks,
    compute_reprojection_residuals,
    filter_dynamic,
)
from semantic_vo import depth_prior, hard_filter, motion_compensation, soft_weighting
from stereo_vo.dataset import StereoCalibration, StereoFramePair
from stereo_vo.pipeline import (
    KP_DYNAMIC_REJECTED,
    KP_PARKED_CAR_RETAINED,
    StereoVOPipeline,
)

H, W = 120, 200


def _camera_K() -> np.ndarray:
    return np.array([[700.0, 0.0, 100.0], [0.0, 700.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ------------------------------------------------------------------ FR-14: Temporal Filter
def test_compute_reprojection_residuals_static_vs_moving() -> None:
    """Static 3D landmarks have ~0 px residual; moving vehicle points exceed tau_motion."""
    K = _camera_K()
    # Camera moved forward by +2.0 m along Z from t-2 to t -> points move by -2.0 m in cam frame
    T_curr_from_t2 = np.eye(4, dtype=np.float64)
    T_curr_from_t2[2, 3] = -2.0

    # 10 static points (parked car) & 10 moving points (car shifted +0.8 m laterally in world)
    rng = np.random.default_rng(7)
    pts_static_t2 = np.column_stack([rng.uniform(-3, 3, 10), rng.uniform(-1, 1, 10), rng.uniform(12, 25, 10)])
    pts_moving_t2 = np.column_stack([rng.uniform(-2, 2, 10), rng.uniform(-1, 1, 10), rng.uniform(12, 25, 10)])

    # True observed 2D projections at frame t
    def _proj(pts_cam: np.ndarray) -> np.ndarray:
        uv_h = pts_cam @ K.T
        return uv_h[:, :2] / uv_h[:, 2:3]

    obs_static_t = _proj(pts_static_t2 + np.array([0.0, 0.0, -2.0]))
    obs_moving_t = _proj(pts_moving_t2 + np.array([0.8, 0.0, -2.0]))  # +0.8 m lateral object motion

    res_static = compute_reprojection_residuals(pts_static_t2, obs_static_t, T_curr_from_t2, K)
    res_moving = compute_reprojection_residuals(pts_moving_t2, obs_moving_t, T_curr_from_t2, K)

    assert np.all(res_static < 1e-6)
    assert np.all(res_moving > 15.0)  # 700 * 0.8 / 25 >= 22 px


def test_temporal_filter_parked_vs_moving_acceptance() -> None:
    """FR-14 acceptance: 0% false moving on parked car; 100% (>80%) flagged on moving car."""
    M = np.zeros((H, W), dtype=bool)
    inst = np.zeros((H, W), dtype=np.int32)
    # Instance 1: parked car on left; Instance 2: moving car on right
    M[40:80, 20:70] = True
    inst[40:80, 20:70] = 1
    M[40:80, 120:170] = True
    inst[40:80, 120:170] = 2

    rng = np.random.default_rng(42)
    pts_parked = np.column_stack([rng.uniform(25, 65, 30), rng.uniform(45, 75, 30)])
    pts_moving = np.column_stack([rng.uniform(125, 165, 30), rng.uniform(45, 75, 30)])
    pts_all = np.vstack([pts_parked, pts_moving])

    # Parked car has small noise (~0.8 px) + 1 single outlier match (10 px) -> median stays < 2.5 px
    res_parked = rng.uniform(0.2, 1.5, 30)
    res_parked[0] = 10.0
    res_moving = rng.uniform(6.0, 14.0, 30)
    res_all = np.concatenate([res_parked, res_moving])

    cfg = {"semantic": {"mode": "hard_temporal", "tau_motion": 2.5}}
    is_moving = filter_dynamic(M, res_all, cfg, pts2d=pts_all, instance_ids=inst)

    assert not np.any(is_moving[:30])  # 0% false moving on parked car (instance median voting)
    assert np.mean(is_moving[30:]) > 0.80  # 100% of moving car keypoints flagged

    M_mov, M_park = build_motion_masks(M, pts_all, is_moving, instance_ids=inst)
    assert np.any(M_mov) and not np.any(M_mov[:, :80])  # only right car marked moving
    assert np.any(M_park) and np.all(M_park[40:80, 20:70])  # left car fully retained as parked


def test_temporal_filter_pixel_grid_mode_ir4() -> None:
    """IR-4 parity: filter_dynamic(M_2d, residuals_2d, cfg) returns (H, W) bool mask."""
    M = np.zeros((H, W), dtype=bool)
    M[20:40, 20:40] = True
    M[60:80, 100:120] = True
    residuals = np.zeros((H, W), dtype=np.float64)
    residuals[20:40, 20:40] = 0.5   # parked
    residuals[60:80, 100:120] = 8.0  # moving

    cfg = {"semantic": {"mode": "hard_temporal", "tau_motion": 2.5}}
    mov = filter_dynamic(M, residuals, cfg)
    assert mov.shape == (H, W) and mov.dtype == bool
    assert not np.any(mov[20:40, 20:40])
    assert np.all(mov[60:80, 100:120])


# ------------------------------------------------------------------ FR-15: Hard Filter
def test_hard_filter_100_pts_parked_vs_moving_and_dilation() -> None:
    """FR-15 acceptance: 100 pts (30 parked -> 100 kept; 30 moving -> 70 kept; r=2 removes neighbours)."""
    M = np.zeros((H, W), dtype=bool)
    M[40:80, 40:90] = True  # car box

    rng = np.random.default_rng(10)
    pts_bg = np.column_stack([rng.uniform(110, 190, 70), rng.uniform(10, 110, 70)])
    pts_car = np.column_stack([rng.uniform(45, 85, 30), rng.uniform(45, 75, 30)])
    kpts = np.vstack([pts_bg, pts_car])

    # Case 1: 30 pts on PARKED car -> hard_temporal keeps all 100, mask_only drops 30
    is_moving_parked = np.zeros((H, W), dtype=bool)
    kept_m2 = hard_filter.apply(kpts, M, is_moving_parked, {"semantic": {"mode": "hard_temporal", "dilation": 0}})
    kept_mask_only = hard_filter.apply(kpts, M, is_moving_parked, {"semantic": {"mode": "mask_only", "dilation": 0}})
    assert len(kept_m2) == 100
    assert len(kept_mask_only) == 70

    # Case 2: 30 pts on MOVING car -> hard_temporal drops 30 -> 70 kept
    is_moving_car = M.copy()
    kept_moving = hard_filter.apply(kpts, M, is_moving_car, {"semantic": {"mode": "hard_temporal", "dilation": 0}})
    assert len(kept_moving) == 70

    # Case 3: Dilation r=2 removes a boundary neighbour 1 px outside M
    kpts_with_neighbor = np.vstack([kpts, np.array([[39.0, 60.0]])])  # 1 px left of M[:, 40:90]
    kept_r0 = hard_filter.apply(
        kpts_with_neighbor, M, is_moving_car, {"semantic": {"mode": "hard_temporal", "dilation": 0}}
    )
    kept_r2 = hard_filter.apply(
        kpts_with_neighbor, M, is_moving_car, {"semantic": {"mode": "hard_temporal", "dilation": 2}}
    )
    assert len(kept_r0) == 71  # neighbour kept when r=0
    assert len(kept_r2) == 70  # neighbour removed when r=2


# ------------------------------------------------------------------ End-to-End M2 vs M2-mask
class _ParkedCarStereoSequence:
    """Synthetic stereo sequence where the entire textured scene (including a parked car patch) is static."""

    def __init__(self, num_frames: int = 5) -> None:
        P0 = np.array(
            [[700.0, 0.0, 160.0, 0.0], [0.0, 700.0, 120.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        P1 = np.array(
            [[700.0, 0.0, 160.0, -378.0], [0.0, 700.0, 120.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        self.calib = StereoCalibration(
            P0=P0, P1=P1, P2=None, P3=None, K=P0[:, :3].copy(), f=700.0, fy=700.0, cx=160.0, cy=120.0, baseline=0.54
        )
        self.num_frames = num_frames
        # Zero ego-motion -> exact static scene (every point has 0 px reprojection residual)
        self.poses_gt = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], num_frames, axis=0)
        rng = np.random.default_rng(99)
        self._img_l = rng.integers(20, 235, size=(240, 320), dtype=np.uint8)
        self._img_r = np.roll(self._img_l, shift=-14, axis=1)

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int) -> StereoFramePair:
        return StereoFramePair(
            index=idx,
            timestamp=float(idx) * 0.1,
            left_img=self._img_l.copy(),
            right_img=self._img_r.copy(),
            gt_pose=self.poses_gt[idx],
        )


def test_pipeline_m2_keeps_parked_car_while_m2_mask_deletes_it(tmp_path: Path) -> None:
    """Integration: M2 (hard_temporal) retains parked car keypoints; M2-mask blindly drops them."""

    class _ParkedCarSegmenter:
        def segment(self, image: np.ndarray, frame_idx: int | None = None) -> SegmentationResult:
            h, w = image.shape[:2]
            labels = np.full((h, w), CITYSCAPES_NAME_TO_ID["road"], dtype=np.uint8)
            conf = np.full((h, w), 0.92, dtype=np.float32)
            inst = np.zeros((h, w), dtype=np.int32)
            # Large parked car covering center region
            labels[60:180, 80:240] = CITYSCAPES_NAME_TO_ID["car"]
            conf[60:180, 80:240] = 0.90
            inst[60:180, 80:240] = 1
            return SegmentationResult(labels=labels, confidence=conf, instance_ids=inst, latency_ms=2.0, num_instances=1)

    seq = _ParkedCarStereoSequence(num_frames=5)
    cfg_mask_only = load_config(Path("configs/mask_only.yaml"))
    cfg_hard_temp = load_config(Path("configs/hard_temporal.yaml"))

    res_blind = list(
        StereoVOPipeline(seq, cfg_mask_only, 0, 5, segmenter=_ParkedCarSegmenter()).step()  # type: ignore[arg-type]
    )
    res_selective = list(
        StereoVOPipeline(seq, cfg_hard_temp, 0, 5, segmenter=_ParkedCarSegmenter()).step()  # type: ignore[arg-type]
    )

    # On frame 3 (after 3-frame window t-2..t is active):
    f_blind = res_blind[3]
    f_sel = res_selective[3]

    # Blind M2-mask drops parked-car keypoints and keeps 0 parked cars
    assert f_blind.num_dynamic_rejected > 0
    assert f_blind.num_parked_retained == 0
    assert np.any(f_blind.kp_status == KP_DYNAMIC_REJECTED)
    assert f_blind.parked_kept == 0.0

    # Selective M2 keeps parked-car keypoints (0 rejected, >0 retained & tagged Yellow)
    assert f_sel.num_dynamic_rejected == 0
    assert f_sel.num_parked_retained > 0
    assert np.any(f_sel.kp_status == KP_PARKED_CAR_RETAINED)
    assert f_sel.parked_kept > 0.0
    assert f_sel.num_inliers > f_blind.num_inliers


# ------------------------------------------------------------------ FR-16: Soft-Weighting (M2b)
def test_soft_weighting_lut_class_and_motion_bounds() -> None:
    """FR-16 acceptance: LUT weights stay in [0.30, 0.95], preserve parked cars, obey alpha & as_matrix."""
    cfg_sw = load_config(Path("configs/soft_weight.yaml"))
    labels = np.array(
        [
            CITYSCAPES_NAME_TO_ID["road"],
            CITYSCAPES_NAME_TO_ID["building"],
            CITYSCAPES_NAME_TO_ID["pole"],
            CITYSCAPES_NAME_TO_ID["car"],     # parked car
            CITYSCAPES_NAME_TO_ID["person"],  # pedestrian
            CITYSCAPES_NAME_TO_ID["car"],     # moving car
            255,                              # unlabeled static
        ],
        dtype=np.int32,
    )
    is_moving = np.array([False, False, False, False, True, True, False], dtype=bool)
    conf = np.array([0.95, 0.92, 0.90, 0.95, 0.95, 0.95, 0.0], dtype=np.float64)

    w = soft_weighting.weights(conf, labels, is_moving, cfg_sw)
    assert w.shape == (7,)
    assert np.all((w >= 0.30) & (w <= 0.95))
    # Ordering: static (road/building) >= parked_car > pedestrian > moving_car
    assert np.isclose(w[0], 0.95) and np.isclose(w[1], 0.95)
    assert np.isclose(w[2], 0.90)
    assert w[3] >= 0.90  # parked car retained near 0.90-0.95
    assert w[3] > w[4] > w[5]

    # Ablation A4: alpha=1.0 hits exact LUT values; alpha=0.5 is gentler on moving car
    cfg_a1 = {"soft_weight": {**cfg_sw["soft_weight"], "alpha": 1.0}}
    cfg_a05 = {"soft_weight": {**cfg_sw["soft_weight"], "alpha": 0.5}}
    w_a1 = soft_weighting.weights(np.ones(7), labels, is_moving, cfg_a1)
    w_a05 = soft_weighting.weights(np.ones(7), labels, is_moving, cfg_a05)
    assert np.isclose(w_a1[5], 0.30)
    assert w_a05[5] > w_a1[5]

    # Diagonal matrix option & disabled no-op (NFR-3)
    W_mat = soft_weighting.weights(conf, labels, is_moving, cfg_sw, as_matrix=True)
    assert W_mat.shape == (7, 7)
    assert np.allclose(np.diag(W_mat), w)
    assert np.allclose(W_mat - np.diag(np.diag(W_mat)), 0.0)

    w_off = soft_weighting.weights(conf, labels, is_moving, {"soft_weight": {"enabled": False}})
    assert np.allclose(w_off, 1.0)


def test_soft_weighting_sigmoid_mode_and_2d_sampling() -> None:
    """FR-16: sigmoid mode down-weights high-confidence moving pixels more than low-confidence ones."""
    labels_2d = np.full((H, W), CITYSCAPES_NAME_TO_ID["road"], dtype=np.uint8)
    conf_2d = np.zeros((H, W), dtype=np.float32)
    is_moving_2d = np.zeros((H, W), dtype=bool)

    # Low-confidence moving car on left, high-confidence moving car on right
    labels_2d[30:60, 20:50] = CITYSCAPES_NAME_TO_ID["car"]
    conf_2d[30:60, 20:50] = 0.25
    is_moving_2d[30:60, 20:50] = True

    labels_2d[30:60, 120:150] = CITYSCAPES_NAME_TO_ID["car"]
    conf_2d[30:60, 120:150] = 0.95
    is_moving_2d[30:60, 120:150] = True

    pts2d = np.array([[5.0, 5.0], [35.0, 45.0], [135.0, 45.0]], dtype=np.float64)
    cfg_sig = {
        "soft_weight": {
            "enabled": True,
            "mode": "sigmoid",
            "alpha": 1.0,
            "sigmoid_k": 6.0,
            "table": {"road": 0.95, "parked_car": 0.90, "pedestrian": 0.50, "moving_car": 0.30},
        }
    }
    w = soft_weighting.weights(conf_2d, labels_2d, is_moving_2d, cfg_sig, pts2d=pts2d)
    assert np.all((w >= 0.30) & (w <= 0.95))
    assert np.isclose(w[0], 0.95)  # road
    assert w[1] > w[2]             # low-conf moving car has higher weight than high-conf moving car


def test_pipeline_m2b_soft_weighting_preserves_features_and_logs_w_mean(tmp_path: Path) -> None:
    """Integration: M2b (soft_weight) preserves feature count, runs Hybrid BA with W, and logs w_mean."""

    class _ParkedCarSegmenter:
        def segment(self, image: np.ndarray, frame_idx: int | None = None) -> SegmentationResult:
            h, w = image.shape[:2]
            labels = np.full((h, w), CITYSCAPES_NAME_TO_ID["road"], dtype=np.uint8)
            conf = np.full((h, w), 0.92, dtype=np.float32)
            inst = np.zeros((h, w), dtype=np.int32)
            labels[60:180, 80:240] = CITYSCAPES_NAME_TO_ID["car"]
            conf[60:180, 80:240] = 0.90
            inst[60:180, 80:240] = 1
            return SegmentationResult(labels=labels, confidence=conf, instance_ids=inst, latency_ms=2.0, num_instances=1)

    seq = _ParkedCarStereoSequence(num_frames=5)
    cfg_sw = load_config(Path("configs/soft_weight.yaml"))
    # Use ORB so test runs deterministically without external SuperPoint weights
    cfg_sw["feature"]["type"] = "orb"

    out_dir = tmp_path / "m2b_run"
    summary = StereoVOPipeline(seq, cfg_sw, 0, 5, segmenter=_ParkedCarSegmenter()).run(output_dir=out_dir)  # type: ignore[arg-type]

    assert len(summary.poses_pred) == 5
    rec_f3 = summary.per_frame_records[3]
    assert rec_f3["num_dynamic_rejected"] == 0
    assert rec_f3["num_parked_retained"] > 0
    assert 0.30 <= rec_f3["w_mean"] <= 0.96
    assert (out_dir / "per_frame.csv").is_file()
    assert "w_mean" in (out_dir / "per_frame.csv").read_text(encoding="utf-8").splitlines()[0]


# ------------------------------------------------------------------ FR-18: Depth Prior
def test_depth_prior_regularize_and_bbox_extraction() -> None:
    """FR-18 acceptance: D_sem = f * W_obj / w_bbox pulls noisy depth toward prior; lambda=0 is no-op."""
    cfg_m3 = load_config(Path("configs/motion_comp.yaml"))

    # Synthesize a 100 px wide car bbox -> at f=700, W_car=1.8 m => D_sem = 12.6 m
    labels = np.full((H, W), 255, dtype=np.uint8)
    inst = np.zeros((H, W), dtype=np.int32)
    labels[40:90, 50:151] = CITYSCAPES_NAME_TO_ID["car"]
    inst[40:90, 50:151] = 1

    bboxes = depth_prior.extract_bboxes_from_instances(labels, inst, cfg_m3)
    assert len(bboxes) == 1
    assert bboxes[0]["class_name"] == "car"
    assert np.isclose(bboxes[0]["width_px"], 100.0)

    pts2d = np.array([[10.0, 10.0], [100.0, 65.0]], dtype=np.float64)
    depths_raw = np.array([25.0, 18.0], dtype=np.float64)  # car stereo depth biased +5.4 m too far

    # With lambda = 1.0 -> exact midpoint (18.0 + 12.6) / 2 = 15.3 m
    cfg_lam1 = {"depth_prior": {**cfg_m3["depth_prior"], "enabled": True, "lambda": 1.0}}
    z_reg = depth_prior.regularize(depths_raw, bboxes, cfg_lam1, pts2d=pts2d, focal_length=700.0)
    assert np.isclose(z_reg[0], 25.0)  # background untouched
    assert np.isclose(z_reg[1], 15.3, atol=1e-3)

    # With lambda = 0.0 -> clean no-op (NFR-3, CR-6)
    cfg_lam0 = {"depth_prior": {**cfg_m3["depth_prior"], "enabled": True, "lambda": 0.0}}
    z_noop = depth_prior.regularize(depths_raw, bboxes, cfg_lam0, pts2d=pts2d, focal_length=700.0)
    assert np.allclose(z_noop, depths_raw)


# ------------------------------------------------------------------ FR-17: Motion Compensation (M3)
def test_motion_compensation_icp_recovery_and_rigid_only_warp() -> None:
    """FR-17 acceptance: ICP recovers 6-DoF T_obj, warps rigid cars only (never person), and Jacobian matches FD."""
    rng = np.random.default_rng(123)
    pts_prev = np.column_stack(
        [rng.uniform(-1.0, 1.0, 25), rng.uniform(-0.8, 0.8, 25), rng.uniform(14.0, 18.0, 25)]
    )
    # True rigid car motion: 5 deg yaw + translation (+0.6, 0.0, -0.4) m
    theta = np.radians(5.0)
    R_true = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float64,
    )
    t_true = np.array([0.6, 0.0, -0.4], dtype=np.float64)
    T_true = np.eye(4, dtype=np.float64)
    T_true[:3, :3] = R_true
    T_true[:3, 3] = t_true

    pts_curr = (pts_prev @ R_true.T) + t_true
    cfg_m3 = load_config(Path("configs/motion_comp.yaml"))

    transforms = motion_compensation.estimate({1: pts_prev}, {1: pts_curr}, cfg_m3, init_matched=True)
    assert 1 in transforms
    T_est = transforms[1]
    assert np.allclose(T_est[:3, :3], R_true, atol=1e-3)
    assert np.allclose(T_est[:3, 3], t_true, atol=1e-3)

    # Forward pseudo-static warp & inverse unwarp are exact inverses
    pts_pseudo = motion_compensation.warp_to_pseudo_static(pts_prev, T_est)
    assert np.allclose(pts_pseudo, pts_curr, atol=1e-3)
    pts_back = motion_compensation.unwarp_points(pts_curr, T_est)
    assert np.allclose(pts_back, pts_prev, atol=1e-3)

    # Non-rigid class (person) must NEVER be warped
    pts_person_prev = pts_prev[:6]
    pts_person_curr = pts_curr[:6]
    m_pts3d = np.vstack([pts_prev, pts_person_prev])
    m_pts3d_curr = np.vstack([pts_curr, pts_person_curr])
    m_pts2d = np.zeros((len(m_pts3d), 2), dtype=np.float64)
    comp = motion_compensation.compensate_rigid_objects(
        m_pts3d_prev=m_pts3d,
        m_pts2d_curr=m_pts2d,
        m_pts3d_curr_valid=m_pts3d_curr,
        m_has_curr_3d=np.ones(len(m_pts3d), dtype=bool),
        is_moving=np.ones(len(m_pts3d), dtype=bool),
        instance_ids_kpts=np.array([1] * 25 + [2] * 6, dtype=np.int32),
        class_ids_kpts=np.array(
            [CITYSCAPES_NAME_TO_ID["car"]] * 25 + [CITYSCAPES_NAME_TO_ID["person"]] * 6,
            dtype=np.int32,
        ),
        T_rel_init=np.eye(4, dtype=np.float64),
        cfg=cfg_m3,
    )
    assert int(np.sum(comp["comp_mask"])) == 25
    assert not np.any(comp["comp_mask"][25:])  # person never warped

    # NFR-5: Verify analytic de/dv_obj Jacobian block against finite differences
    K = _camera_K()
    J_ana = motion_compensation.object_velocity_jacobian(pts_prev[:3], K, dt=0.1)
    assert J_ana.shape == (6, 6)
    eps = 1e-6
    for col in range(6):
        dv = np.zeros(6, dtype=np.float64)
        dv[col] = eps
        # Perturb P -> P + dt*(v + w x P)
        v_lin, w_ang = dv[:3], dv[3:]
        p_plus = pts_prev[:3] + 0.1 * (v_lin + np.cross(w_ang, pts_prev[:3]))
        p_minus = pts_prev[:3] - 0.1 * (v_lin + np.cross(w_ang, pts_prev[:3]))
        uv_p = (p_plus @ K.T)[:, :2] / (p_plus @ K.T)[:, 2:3]
        uv_m = (p_minus @ K.T)[:, :2] / (p_minus @ K.T)[:, 2:3]
        fd = ((uv_p - uv_m) / (2.0 * eps)).reshape(-1)
        assert np.allclose(J_ana[:, col], fd, atol=1e-4)


def test_pipeline_m3_and_no_compensation_fallback(tmp_path: Path) -> None:
    """Integration: M3 (motion_comp.yaml) runs cleanly both with and without --no-compensation (CR-6)."""

    class _ParkedCarSegmenter:
        def segment(self, image: np.ndarray, frame_idx: int | None = None) -> SegmentationResult:
            h, w = image.shape[:2]
            labels = np.full((h, w), CITYSCAPES_NAME_TO_ID["road"], dtype=np.uint8)
            conf = np.full((h, w), 0.92, dtype=np.float32)
            inst = np.zeros((h, w), dtype=np.int32)
            labels[60:180, 80:240] = CITYSCAPES_NAME_TO_ID["car"]
            conf[60:180, 80:240] = 0.90
            inst[60:180, 80:240] = 1
            return SegmentationResult(labels=labels, confidence=conf, instance_ids=inst, latency_ms=2.0, num_instances=1)

    seq = _ParkedCarStereoSequence(num_frames=5)
    cfg_m3 = load_config(Path("configs/motion_comp.yaml"))
    cfg_m3["feature"]["type"] = "orb"

    sum_m3 = StereoVOPipeline(seq, cfg_m3, 0, 5, segmenter=_ParkedCarSegmenter()).run(output_dir=tmp_path / "m3")  # type: ignore[arg-type]
    sum_no_comp = StereoVOPipeline(
        seq, cfg_m3, 0, 5, no_compensation=True, segmenter=_ParkedCarSegmenter()  # type: ignore[arg-type]
    ).run(output_dir=tmp_path / "m3_nocomp")

    assert len(sum_m3.poses_pred) == 5
    assert len(sum_no_comp.poses_pred) == 5
    assert "num_compensated" in sum_m3.per_frame_records[3]
    assert sum_no_comp.per_frame_records[3]["num_compensated"] == 0
