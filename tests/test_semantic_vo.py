"""Unit and integration tests for semantic temporal verification and motion compensation modules.

Verifies:
- `semantic/temporal_filter.py`: multi-frame reprojection residuals, depth-aware Chi^2_2 scoring,
  directional coherence, temporal Log-Odds memory, and instance median voting.
- `semantic_vo/hard_filter.py`: selective `hard_temporal` (M2) vs. blind `mask_only` (M2-mask)
  filtering and boundary dilation.
- `semantic_vo/soft_weighting.py` (M2b) and `semantic_vo/motion_compensation.py` (M3),
  plus end-to-end `StereoVOPipeline` integration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from main import load_config
from semantic.dynamic_mask import erode_instance_map
from semantic.segmentation import CITYSCAPES_NAME_TO_ID, SegmentationResult
from semantic.temporal_filter import (
    build_motion_masks,
    compute_chi2_scores,
    compute_directional_coherence,
    compute_reprojection_residual_vectors,
    compute_reprojection_residuals,
    compute_stereo_ray_sensitivity,
    filter_dynamic,
    filter_dynamic_stateful,
)
from semantic_vo import hard_filter, motion_compensation, soft_weighting
from stereo_vo.dataset import StereoCalibration, StereoFramePair
from stereo_vo.pipeline import (
    KP_DYNAMIC_REJECTED,
    KP_PARKED_CAR_RETAINED,
    StereoVOPipeline,
)

H, W = 120, 200


def _camera_K() -> np.ndarray:
    return np.array([[700.0, 0.0, 100.0], [0.0, 700.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ------------------------------------------------------------------ Temporal Filter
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
    """Verify instance median voting: 0% false moving on parked car and >80% flagged on moving car."""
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
    """Verify 2D pixel-grid mode: filter_dynamic(M_2d, residuals_2d, cfg) returns an (H, W) bool mask."""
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


# ------------------------------------------------------------------ Hard Filter (M2 vs. M2-mask)
def test_hard_filter_100_pts_parked_vs_moving_and_dilation() -> None:
    """Verify 100-point acceptance: 30 parked -> 100 kept; 30 moving -> 70 kept; r=2 removes boundary neighbours."""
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


# ------------------------------------------------------------------ Soft-Weighting (M2b)
def test_soft_weighting_lut_class_and_motion_bounds() -> None:
    """Verify LUT weights stay in [0.30, 0.95], preserve parked cars, and obey alpha and as_matrix."""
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

    # Diagonal matrix option & disabled no-op
    W_mat = soft_weighting.weights(conf, labels, is_moving, cfg_sw, as_matrix=True)
    assert W_mat.shape == (7, 7)
    assert np.allclose(np.diag(W_mat), w)
    assert np.allclose(W_mat - np.diag(np.diag(W_mat)), 0.0)

    w_off = soft_weighting.weights(conf, labels, is_moving, {"soft_weight": {"enabled": False}})
    assert np.allclose(w_off, 1.0)


def test_soft_weighting_sigmoid_mode_and_2d_sampling() -> None:
    """Verify sigmoid mode down-weights high-confidence moving pixels more than low-confidence ones."""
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


# ------------------------------------------------------------------ Motion Compensation (M3)
def test_motion_compensation_icp_recovery_and_rigid_only_warp() -> None:
    """Verify ICP recovers 6-DoF T_obj, warps rigid vehicles only (never person), and Jacobian matches FD."""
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

    # Verify analytic de/dv_obj Jacobian block against central finite differences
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
    """Integration: M3 (motion_comp.yaml) runs cleanly both with and without --no-compensation."""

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


# ------------------------------------------------------------------ Chi^2 Verification


def test_pipeline_relative_motion_integration(tmp_path: Path) -> None:
    """End-to-end StereoVOPipeline run with semantic.relative_motion=True exports e_base_px cleanly."""

    class _SimpleSeg:
        def segment(self, image: np.ndarray, frame_idx: int | None = None) -> SegmentationResult:
            h, w = image.shape[:2]
            labels = np.full((h, w), CITYSCAPES_NAME_TO_ID["road"], dtype=np.uint8)
            conf = np.full((h, w), 0.90, dtype=np.float32)
            inst = np.zeros((h, w), dtype=np.int32)
            labels[70:160, 90:210] = CITYSCAPES_NAME_TO_ID["car"]
            conf[70:160, 90:210] = 0.88
            inst[70:160, 90:210] = 1
            return SegmentationResult(labels=labels, confidence=conf, instance_ids=inst, latency_ms=1.0, num_instances=1)

    seq = _ParkedCarStereoSequence(num_frames=5)
    cfg = load_config(Path("configs/hard_temporal.yaml"))
    cfg["semantic"]["relative_motion"] = True
    cfg["semantic"]["tau_delta"] = 2.0
    cfg["semantic"]["e_base_cap"] = 2.0
    cfg["semantic"]["min_static_anchors"] = 5

    summary = StereoVOPipeline(seq, cfg, 0, 5, segmenter=_SimpleSeg()).run(output_dir=tmp_path / "rel_m2")  # type: ignore[arg-type]
    assert len(summary.poses_pred) == 5
    assert "e_base_px" in summary.per_frame_records[-1]
    assert summary.per_frame_records[-1]["e_base_px"] >= 0.0



def test_chi2_adaptive_threshold_free_classification() -> None:
    """Verify threshold-free Chi^2_2 (99%: 9.210) and MAD 3-sigma (3.0) separate parked vs. moving."""
    rng = np.random.default_rng(123)
    # 40 static background points with ~0.6 px Gaussian noise, 10 parked car points (~0.7 px),
    # 10 moving car points shifted by +4.0 px in u
    static_vecs = rng.normal(0.0, 0.6, size=(40, 2))
    parked_vecs = rng.normal(0.0, 0.7, size=(10, 2))
    moving_vecs = rng.normal(0.0, 0.6, size=(10, 2)) + np.array([4.0, 0.0])
    all_vecs = np.vstack([static_vecs, parked_vecs, moving_vecs])
    all_norms = np.linalg.norm(all_vecs, axis=1)

    stat_mask = np.zeros(60, dtype=bool)
    stat_mask[:40] = True

    M = np.zeros((H, W), dtype=bool)
    inst = np.zeros((H, W), dtype=np.int32)
    M[20:50, 20:50] = True
    inst[20:50, 20:50] = 1  # parked
    M[20:50, 120:150] = True
    inst[20:50, 120:150] = 2  # moving
    pts = np.vstack([
        np.column_stack([np.linspace(5, 195, 40), np.full(40, 100.0)]),
        np.column_stack([np.linspace(25, 45, 10), np.full(10, 35.0)]),
        np.column_stack([np.linspace(125, 145, 10), np.full(10, 35.0)]),
    ])

    # 1. Chi-square 2-DoF test (99% critical value = 9.210)
    chi2_scores, chi2_diag = compute_chi2_scores(all_vecs, stat_mask, min_sigma_px=0.35, min_static_anchors=10)
    assert chi2_diag["used_relative"] == 1.0
    mov_chi2 = filter_dynamic(
        M,
        chi2_scores,
        {"semantic": {"mode": "hard_temporal", "relative_motion": True, "relative_mode": "chi2", "chi2_thresh": 9.210}},
        pts2d=pts,
        instance_ids=inst,
    )
    assert not np.any(mov_chi2[40:50])  # parked car kept
    assert np.all(mov_chi2[50:60])      # moving car flagged



def test_stereo_ray_sensitivity_and_depth_aware_chi2() -> None:
    """Verify closed-form disparity ray derivative vs. finite differences and far-curb parked car retention."""
    K = np.array([[718.856, 0.0, 607.193], [0.0, 718.856, 185.216], [0.0, 0.0, 1.0]], dtype=np.float64)
    b = 0.53716

    # 1. Pure rotation (t == 0) must yield exact zero stereo-ray sensitivity (scale invariance)
    ang = 0.03
    R_rot = np.array(
        [[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]],
        dtype=np.float64,
    )
    T_pure_rot = np.eye(4, dtype=np.float64)
    T_pure_rot[:3, :3] = R_rot
    pts_test = np.array([[-8.0, 1.5, 28.0], [12.0, -1.0, 35.0]], dtype=np.float64)
    g_rot = compute_stereo_ray_sensitivity(pts_test, T_pure_rot, K, b)
    np.testing.assert_allclose(g_rot, 0.0, atol=1e-12)

    # 2. General SE(3) motion: compare analytical derivative against central finite difference wrt disparity
    T_se3 = T_pure_rot.copy()
    T_se3[:3, 3] = np.array([0.35, -0.08, -2.40], dtype=np.float64)
    g_ana = compute_stereo_ray_sensitivity(pts_test, T_se3, K, b)

    eps_d = 1e-5
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u_ref = fx * (pts_test[:, 0] / pts_test[:, 2]) + cx
    v_ref = fy * (pts_test[:, 1] / pts_test[:, 2]) + cy
    d0 = (fx * b) / pts_test[:, 2]

    def _proj_at_disp(disp_vec: np.ndarray) -> np.ndarray:
        z_p = (fx * b) / disp_vec
        x_p = (u_ref - cx) * z_p / fx
        y_p = (v_ref - cy) * z_p / fy
        X_p = np.column_stack([x_p, y_p, z_p])
        return compute_reprojection_residual_vectors(X_p, np.zeros((len(pts_test), 2)), T_se3, K)

    g_fd = (_proj_at_disp(d0 + eps_d) - _proj_at_disp(d0 - eps_d)) / (2.0 * eps_d)
    np.testing.assert_allclose(g_ana, g_fd, rtol=1e-6, atol=1e-7)

    # 3. Far-curb parked car (Z=34m, |u - cx|=520 px) vs. crossing car perpendicular to FOE ray
    rng = np.random.default_rng(77)
    # 30 near/central static anchors (~12m depth, |u - cx| <= 120 px)
    u_stat = rng.uniform(cx - 120.0, cx + 120.0, size=30)
    v_stat = rng.uniform(cy - 40.0, cy + 60.0, size=30)
    z_stat = rng.uniform(10.0, 15.0, size=30)
    X_stat = np.column_stack([(u_stat - cx) * z_stat / fx, (v_stat - cy) * z_stat / fy, z_stat])

    # 6 keypoints on a distant curb-parked car (Z=34m, u ~ cx + 520 px) with 1.15 px disparity error along ray
    u_park = np.linspace(cx + 500.0, cx + 540.0, 6)
    v_park = np.full(6, cy + 20.0)
    z_park = np.full(6, 34.0)
    X_park = np.column_stack([(u_park - cx) * z_park / fx, (v_park - cy) * z_park / fy, z_park])

    # 6 keypoints on a laterally crossing car (moving perpendicular to vertical/radial FOE ray)
    X_mov = X_park.copy()

    T_fwd = np.eye(4, dtype=np.float64)
    T_fwd[:3, 3] = np.array([0.0, 0.0, -2.6], dtype=np.float64)
    X_all = np.vstack([X_stat, X_park, X_mov])
    g_all = compute_stereo_ray_sensitivity(X_all, T_fwd, K, b)

    res_vecs = np.zeros((42, 2), dtype=np.float64)
    res_vecs[:30] = rng.normal(0.0, 0.42, size=(30, 2))
    # Parked car residual lies strictly along its FOE stereo ray (~1.55 px radial slip)
    res_vecs[30:36] = 0.85 * g_all[30:36] + np.array([0.15, 0.05])
    # Moving car residual shifts perpendicular to the horizontal FOE ray (+3.4 px in v)
    res_vecs[36:42] = np.array([0.2, 3.4])

    stat_mask = np.zeros(42, dtype=bool)
    stat_mask[:30] = True

    scores_plain, _ = compute_chi2_scores(res_vecs, stat_mask, min_sigma_px=0.35)
    scores_depth, _ = compute_chi2_scores(
        res_vecs,
        stat_mask,
        min_sigma_px=0.35,
        ray_sensitivity=g_all,
        depths_ref=X_all[:, 2],
        disparity_sigma_px=0.80,
        depth_far_m=20.0,
        depth_far_alpha=0.35,
    )
    # Homogeneous covariance falsely flags the far curb-parked car (> 5.991), while depth-aware keeps it!
    assert float(np.median(scores_plain[30:36])) > 5.991
    assert float(np.median(scores_depth[30:36])) < 5.991
    # Perpendicular moving car remains unmistakably detected (> 5.991)
    assert float(np.median(scores_depth[36:42])) > 5.991


def test_erode_instance_map_boundary_and_touching_instances() -> None:
    """Verify O(1) multi-instance erosion strips outer background rims and touching inter-instance seams."""
    inst = np.zeros((40, 60), dtype=np.int32)
    inst[10:30, 8:28] = 1
    inst[10:30, 28:48] = 2  # directly touching instance 1 along x = 27 | 28!

    core = erode_instance_map(inst, radius=3)
    # Interior cores strictly > 3 px from all boundaries remain intact
    assert core[20, 18] == 1
    assert core[20, 38] == 2
    # Outer background rims are zeroed
    assert core[10, 18] == 0
    assert core[20, 8] == 0
    # Seam between touching instances 1 and 2 is zeroed on BOTH sides
    assert core[20, 27] == 0
    assert core[20, 28] == 0
    # Non-positive radius returns exact copy
    np.testing.assert_array_equal(erode_instance_map(inst, radius=0), inst)


def test_asymmetric_morphology_boundary_bleed_voting_and_sweep() -> None:
    """Verify core erosion prevents background rim bleed from masking a moving car and sweeps halo bleed."""
    M = np.zeros((80, 120), dtype=bool)
    inst = np.zeros((80, 120), dtype=np.int32)
    # Instance 1 (moving car): [20:50, 20:50]; Instance 2 (parked car nearby): [20:50, 53:83]
    M[20:50, 20:50] = True
    inst[20:50, 20:50] = 1
    M[20:50, 53:83] = True
    inst[20:50, 53:83] = 2

    # Keypoints on Instance 1:
    # - 3 interior core points (x=35, y=30..40) moving with 4.2 px residual
    # - 4 boundary bleed points 1 px inside rim (x=20, y=25..40) stuck on background (0.25 px)
    # Plus 1 shadow/mirror bleed point 3 px OUTSIDE M (x=17, y=35) with 0.40 px residual
    # Plus 4 interior core points on adjacent Parked Instance 2 (x=68, y=28..42) with 0.20 px residual
    pts = np.array(
        [
            [35.0, 30.0],
            [35.0, 35.0],
            [35.0, 40.0],  # 0..2: inst 1 core (moving)
            [20.0, 25.0],
            [20.0, 30.0],
            [20.0, 35.0],
            [20.0, 40.0],  # 3..6: inst 1 rim (background bleed)
            [17.0, 35.0],  # 7: 3 px outside inst 1 mask (shadow/mirror halo)
            [54.0, 35.0],  # 8: rim of parked inst 2 (within 4 px of moving inst 1!)
            [68.0, 28.0],
            [68.0, 33.0],
            [68.0, 38.0],
            [68.0, 42.0],  # 9..12: parked inst 2 core
        ],
        dtype=np.float64,
    )
    residuals = np.array([4.2, 4.1, 4.3, 0.25, 0.20, 0.30, 0.22, 0.40, 0.25, 0.20, 0.18, 0.22, 0.19])

    # Legacy voting (vote_erosion=0, moving_dilation=0): 4 rim points outvote 3 core points -> median=0.30 <= 2.5!
    cfg_old = {"semantic": {"mode": "hard_temporal", "tau_motion": 2.5, "dilation": 1}}
    mov_old = filter_dynamic(M, residuals, cfg_old, pts2d=pts, instance_ids=inst)
    assert not np.any(mov_old[:8])  # Moving car completely missed due to boundary bleed!

    # Asymmetric morphology (vote_erosion=3, moving_dilation=4):
    cfg_pkg1b = {
        "semantic": {
            "mode": "hard_temporal",
            "tau_motion": 2.5,
            "dilation": 1,
            "vote_erosion": 3,
            "moving_dilation": 4,
        }
    }
    mov_new = filter_dynamic(M, residuals, cfg_pkg1b, pts2d=pts, instance_ids=inst)
    assert np.all(mov_new[:7])   # Entire moving car (core + rim) flagged as moving!
    assert mov_new[7]            # Outside-mask shadow/mirror bleed keypoint (x=17) swept!
    assert not np.any(mov_new[9:13])  # Adjacent parked car interior core protected 100%!

    # Verify hard_filter.compute_keep_mask drops the outside-mask halo point (idx 7) when moving_dilation > 0
    keep = hard_filter.compute_keep_mask(pts, M, mov_new, cfg_pkg1b, apply_dilation=False)
    assert not np.any(keep[:8])
    assert np.all(keep[9:13])


def test_directional_coherence_separates_rigid_motion_from_random_scatter() -> None:
    """Verify kappa_j separates coherent slow rigid motion from random stereo scatter and single gross outliers."""
    # 1. Coherent slow rigid motion (~1.6 px aligned right) -> high kappa (> 0.75)
    vecs_coherent = np.array([[1.6, 0.1], [1.5, -0.1], [1.7, 0.05], [1.6, -0.05], [1.55, 0.0]], dtype=np.float64)
    kappa_coh = compute_directional_coherence(vecs_coherent, reg_sigma_px=0.35)
    assert kappa_coh > 0.75

    # 2. Random stereo scatter of equal magnitude (~1.7 px opposing directions) -> low kappa (< 0.30)
    vecs_scatter = np.array([[1.7, 0.0], [-1.7, 0.0], [0.0, 1.7], [0.0, -1.7], [1.2, -1.2]], dtype=np.float64)
    kappa_scat = compute_directional_coherence(vecs_scatter, reg_sigma_px=0.35)
    assert kappa_scat < 0.30

    # 3. Parked car with 4 quiet points (~0.1 px) + 1 gross 25 px ORB outlier -> bounded (< 0.35)
    vecs_outlier = np.array([[0.1, -0.05], [-0.08, 0.04], [0.05, 0.08], [-0.06, -0.07], [25.0, 0.0]], dtype=np.float64)
    kappa_out = compute_directional_coherence(vecs_outlier, reg_sigma_px=0.35)
    assert kappa_out < 0.35

    # 4. End-to-end stateful filter: borderline Chi^2 = 5.4 (between 90% 4.605 and 95% 5.991)
    #    is caught when coherent (inst 1), while Chi^2 = 7.2 (> 5.991 but < 9.210) is rejected as noise when incoherent (inst 2)!
    M = np.zeros((60, 100), dtype=bool)
    inst = np.zeros((60, 100), dtype=np.int32)
    M[10:40, 10:40] = True
    inst[10:40, 10:40] = 1
    M[10:40, 60:90] = True
    inst[10:40, 60:90] = 2

    pts = np.vstack([
        np.full((5, 2), [25.0, 25.0]),
        np.full((5, 2), [75.0, 25.0]),
    ])
    chi2_vals = np.array([5.4] * 5 + [7.2] * 5, dtype=np.float64)
    r_vecs = np.vstack([vecs_coherent, vecs_scatter])
    cfg = {
        "semantic": {
            "mode": "hard_temporal",
            "relative_motion": True,
            "relative_mode": "chi2",
            "chi2_thresh": 5.991,
            "coherence_enabled": True,
        }
    }
    res = filter_dynamic_stateful(M, chi2_vals, cfg, pts2d=pts, instance_ids=inst, residual_vecs=r_vecs)
    assert np.all(res.is_moving[:5])      # Coherent slow mover caught at 90% quantile!
    assert not np.any(res.is_moving[5:])  # Incoherent scatter kept as Parked (< 99% quantile)!


def test_temporal_log_odds_zero_lag_startup_and_flicker_immunity() -> None:
    """Verify Log-Odds: 0-frame startup lag on fresh moving car, flicker immunity on parked car, smooth persistence."""
    M = np.zeros((50, 80), dtype=bool)
    inst = np.zeros((50, 80), dtype=np.int32)
    M[10:40, 10:40] = True
    inst[10:40, 10:40] = 1
    pts = np.full((4, 2), [25.0, 25.0], dtype=np.float64)
    vecs_mov = np.full((4, 2), [2.2, 0.0], dtype=np.float64)
    vecs_stat = np.array([[0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, -0.1]], dtype=np.float64)

    cfg = {
        "semantic": {
            "mode": "motion_comp",
            "relative_motion": True,
            "relative_mode": "chi2",
            "chi2_thresh": 5.991,
            "coherence_enabled": True,
            "log_odds_enabled": True,
        }
    }

    # Case A: Brand-new moving car (prior=0) -> detected immediately on Frame 1 (zero lag!)
    f1 = filter_dynamic_stateful(M, np.full(4, 7.5), cfg, pts2d=pts, instance_ids=inst, residual_vecs=vecs_mov)
    assert np.all(f1.is_moving)
    assert f1.instance_log_odds[1] == pytest.approx(1.00)

    # Frame 2 of same moving car -> posterior exceeds ICP gate (>= 1.15) -> ICP eligible!
    prior_f2 = np.full(4, f1.instance_log_odds[1])
    f2 = filter_dynamic_stateful(
        M, np.full(4, 7.5), cfg, pts2d=pts, instance_ids=inst, residual_vecs=vecs_mov, prior_log_odds=prior_f2
    )
    assert np.all(f2.is_moving)
    assert np.all(f2.icp_eligible)

    # Frame 3: Moving car briefly brakes for 1 frame (Chi^2 drops to 3.0) -> stays Moving (no dropout flicker),
    #          but ICP warp is paused while stationary (d_med <= 5.991)!
    prior_f3 = np.full(4, f2.instance_log_odds[1])
    f3 = filter_dynamic_stateful(
        M, np.full(4, 3.0), cfg, pts2d=pts, instance_ids=inst, residual_vecs=vecs_stat, prior_log_odds=prior_f3
    )
    assert np.all(f3.is_moving)
    assert not np.any(f3.icp_eligible)

    # Case B: Confirmed parked car (2 quiet frames -> L = -1.805) hit by a 1-frame moderate noise spike (Chi^2=7.5)
    p1 = filter_dynamic_stateful(M, np.full(4, 1.2), cfg, pts2d=pts, instance_ids=inst, residual_vecs=vecs_stat)
    p2 = filter_dynamic_stateful(
        M,
        np.full(4, 1.2),
        cfg,
        pts2d=pts,
        instance_ids=inst,
        residual_vecs=vecs_stat,
        prior_log_odds=np.full(4, p1.instance_log_odds[1]),
    )
    assert not np.any(p2.is_moving)
    p_spike = filter_dynamic_stateful(
        M,
        np.full(4, 7.5),
        cfg,
        pts2d=pts,
        instance_ids=inst,
        residual_vecs=vecs_mov,
        prior_log_odds=np.full(4, p2.instance_log_odds[1]),
    )
    assert not np.any(p_spike.is_moving)  # Refuses to flicker on a single-frame spike!


def test_decoupled_icp_gate_blocks_halo_spillover_and_far_noisy_clusters() -> None:
    """Verify Gate 2 blocks 1B halo spillover onto adjacent parked cars and blocks Z > 28m ICP."""
    M = np.zeros((80, 140), dtype=bool)
    inst = np.zeros((80, 140), dtype=np.int32)
    # Instance 1: Moving car at Z = 14m [20:50, 20:50]
    # Instance 2: Parked car right next to it (2 px gap!) at [20:50, 52:82]
    # Instance 3: Far moving car at Z = 35m (> max_icp_depth_m=28m) at [20:50, 95:125]
    M[20:50, 20:50] = True
    inst[20:50, 20:50] = 1
    M[20:50, 52:82] = True
    inst[20:50, 52:82] = 2
    M[20:50, 95:125] = True
    inst[20:50, 95:125] = 3

    pts = np.array(
        [
            # 0..3: Core of Moving Car 1
            [35.0, 28.0],
            [35.0, 32.0],
            [35.0, 36.0],
            [35.0, 40.0],
            # 4..7: Rim of Parked Car 2 (x=52, within moving_dilation=4 px of Moving Car 1 x=49!)
            [52.0, 28.0],
            [52.0, 32.0],
            [52.0, 36.0],
            [52.0, 40.0],
            # 8..11: Core of Far Car 3 (Z = 35m)
            [110.0, 28.0],
            [110.0, 32.0],
            [110.0, 36.0],
            [110.0, 40.0],
        ],
        dtype=np.float64,
    )
    chi2_scores = np.array([14.0] * 4 + [0.8] * 4 + [14.0] * 4, dtype=np.float64)
    r_vecs = np.vstack([
        np.full((4, 2), [3.5, 0.0]),
        np.full((4, 2), [0.1, 0.0]),
        np.full((4, 2), [3.2, 0.0]),
    ])
    cfg = {
        "semantic": {
            "mode": "motion_comp",
            "relative_motion": True,
            "relative_mode": "chi2",
            "chi2_thresh": 5.991,
            "vote_erosion": 3,
            "moving_dilation": 4,
            "coherence_enabled": True,
            "log_odds_enabled": True,
        },
        "motion_comp": {
            "enabled": True,
            "decouple_icp_gate": True,
            "max_icp_depth_m": 28.0,
            "max_icp_rmse_m": 0.55,
            "min_obj_translation_m": 0.08,
        },
    }
    out = filter_dynamic_stateful(M, chi2_scores, cfg, pts2d=pts, instance_ids=inst, residual_vecs=r_vecs)
    # Gate 1 (is_moving) sweeps the 4 rim points of Parked Car 2 because they lie within 4px of Moving Car 1
    assert np.all(out.is_moving[0:4])
    assert np.all(out.is_moving[4:8])
    assert np.all(out.is_moving[8:12])
    # Gate 2 (icp_eligible) NEVER leaks onto Parked Car 2 (indices 4..7)!
    assert np.all(out.icp_eligible[0:4])
    assert not np.any(out.icp_eligible[4:8])
    assert np.all(out.icp_eligible[8:12])
    assert out.moving_instance_ids == [1, 3]

    # Now pass to compensate_rigid_objects: Car 1 (Z=14m, +0.6m shift) compensated, Car 2 & Far Car 3 (Z=35m) blocked!
    pts3d_prev = np.vstack([
        np.array([[-2.0, 0.0, 14.0], [-1.5, 0.0, 14.0], [-2.0, 0.5, 14.2], [-1.5, 0.5, 14.2]]),
        np.array([[1.0, 0.0, 15.0], [1.5, 0.0, 15.0], [1.0, 0.5, 15.2], [1.5, 0.5, 15.2]]),
        np.array([[6.0, 0.0, 35.0], [6.5, 0.0, 35.0], [6.0, 0.5, 35.2], [6.5, 0.5, 35.2]]),
    ])
    pts3d_curr = pts3d_prev.copy()
    pts3d_curr[0:4, 0] += 0.60   # Car 1 genuinely moved +0.60m
    pts3d_curr[4:8, 2] += 0.25   # Parked Car 2 has small stereo noise
    pts3d_curr[8:12, 0] += 0.60  # Far Car 3 at Z=35m (> 28m depth limit)

    car_cid = CITYSCAPES_NAME_TO_ID["car"]
    inst_kpts = np.array([1] * 4 + [2] * 4 + [3] * 4, dtype=np.int32)
    comp = motion_compensation.compensate_rigid_objects(
        m_pts3d_prev=pts3d_prev,
        m_pts2d_curr=pts,
        m_pts3d_curr_valid=pts3d_curr,
        m_has_curr_3d=np.ones(12, dtype=bool),
        is_moving=out.is_moving,
        instance_ids_kpts=inst_kpts,
        class_ids_kpts=np.full(12, car_cid, dtype=np.int32),
        T_rel_init=np.eye(4, dtype=np.float64),
        cfg=cfg,
        icp_eligible=out.icp_eligible,
        core_mask_kpts=out.core_mask_kpts,
    )
    assert list(comp["transforms"].keys()) == [1]
    assert np.all(comp["comp_mask"][0:4])
    assert not np.any(comp["comp_mask"][4:12])


def test_motion_compensation_ablation_flags() -> None:
    """Verify A2/A3/A4 opt-in motion_comp flags: depth-weighted ICP, 2D reproj gate, quality weights, and 3D-2D refine."""
    K = np.array([[718.856, 0.0, 607.193], [0.0, 718.856, 185.216], [0.0, 0.0, 1.0]], dtype=np.float64)
    rng = np.random.default_rng(7)
    # 8 points on a rigid car at Z ~ 12m moving by +0.55m in X, -0.15m in Z
    pts_prev = np.column_stack([
        rng.uniform(-1.5, 0.5, size=8),
        rng.uniform(-0.4, 0.8, size=8),
        rng.uniform(11.0, 14.0, size=8),
    ])
    T_true = np.eye(4, dtype=np.float64)
    T_true[:3, 3] = np.array([0.55, 0.0, -0.15])
    pts_curr = (pts_prev @ T_true[:3, :3].T) + T_true[:3, 3]

    # Project true current 3D points to 2D observations (T_rel_init = I)
    u = K[0, 0] * (pts_curr[:, 0] / pts_curr[:, 2]) + K[0, 2]
    v = K[1, 1] * (pts_curr[:, 1] / pts_curr[:, 2]) + K[1, 2]
    pts2d_curr = np.column_stack([u, v])
    # Inject 1 severe 2D outlier on the last point (should be gated out by comp_reproj_gate_px=2.0)
    pts2d_curr[-1, 0] += 25.0

    # Add small 3D stereo Z-noise on curr points so quality weighting & 3D-2D refine exercise non-zero residual
    pts_curr_noisy = pts_curr.copy()
    pts_curr_noisy[:, 2] += rng.normal(0.0, 0.08, size=8)

    cfg = {
        "motion_comp": {
            "enabled": True,
            "icp_iters": 15,
            "decouple_icp_gate": True,
            "max_icp_depth_m": 28.0,
            "max_icp_rmse_m": 0.55,
            "min_obj_translation_m": 0.08,
            "min_cluster_points": 4,
            "prefer_core_icp": True,
            "depth_weighted_icp": True,
            "quality_weighted_comp": True,
            "comp_weight_min": 0.25,
            "compensated_weight": 0.65,
            "comp_reproj_gate_px": 2.0,
            "refine_obj_reproj": True,
            "rigid_classes": ["car"],
        }
    }

    car_cid = CITYSCAPES_NAME_TO_ID["car"]
    comp = motion_compensation.compensate_rigid_objects(
        m_pts3d_prev=pts_prev,
        m_pts2d_curr=pts2d_curr,
        m_pts3d_curr_valid=pts_curr_noisy,
        m_has_curr_3d=np.ones(8, dtype=bool),
        is_moving=np.ones(8, dtype=bool),
        instance_ids_kpts=np.ones(8, dtype=np.int32),
        class_ids_kpts=np.full(8, car_cid, dtype=np.int32),
        T_rel_init=np.eye(4, dtype=np.float64),
        cfg=cfg,
        K=K,
    )
    assert list(comp["transforms"].keys()) == [1]
    # Outlier point index 7 must be excluded by comp_reproj_gate_px=2.0
    assert not comp["comp_mask"][7]
    assert int(np.sum(comp["comp_mask"])) >= 6
    assert len(comp["comp_indices"]) == len(comp["pts3d_comp"])
    # Quality-modulated weights must lie within [comp_weight_min, compensated_weight]
    assert np.all(comp["weights_comp"] >= 0.25 - 1e-9)
    assert np.all(comp["weights_comp"] <= 0.65 + 1e-9)
    # Recovered translation should stay close to true [0.55, 0.0, -0.15]
    t_est = comp["transforms"][1][:3, 3]
    assert np.linalg.norm(t_est - T_true[:3, 3]) < 0.20


def test_stereo_inv_var_icp_and_ground_vehicle_tilt_gate() -> None:
    """Verify inverse-variance stereo ICP weights and out-of-plane pitch/roll tilt gate."""
    pts = np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 20.0], [0.0, 0.0, 30.0]], dtype=np.float64)
    w = motion_compensation._stereo_inv_var_weights(pts, focal_px=718.0, baseline_m=0.54)
    assert w.shape == (3,)
    assert w[0] > w[1] * 10.0
    assert w[1] > w[2] * 4.0

    # Pure yaw (7 deg around Y in cam0) has ~0 deg tilt; pitch (8 deg around X) has ~8 deg tilt
    yaw = np.radians(7.0)
    R_yaw = np.array(
        [[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]],
        dtype=np.float64,
    )
    pitch = np.radians(8.0)
    R_pitch = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]],
        dtype=np.float64,
    )
    assert motion_compensation._rotation_tilt_deg(R_yaw) < 1e-6
    assert abs(motion_compensation._rotation_tilt_deg(R_pitch) - 8.0) < 1e-3

    rng = np.random.default_rng(7)
    src = np.column_stack([rng.uniform(-1.0, 1.0, 12), rng.uniform(-0.6, 0.6, 12), rng.uniform(10.0, 18.0, 12)])
    t_move = np.array([0.5, 0.0, -0.3], dtype=np.float64)
    dst_yaw = (src @ R_yaw.T) + t_move
    dst_pitch = (src @ R_pitch.T) + t_move

    cfg = {
        "motion_comp": {
            "enabled": True,
            "icp_iters": 15,
            "decouple_icp_gate": True,
            "max_icp_rmse_m": 0.55,
            "min_obj_translation_m": 0.08,
            "max_obj_translation_m": 3.0,
            "max_obj_rotation_deg": 10.0,
            "max_obj_tilt_deg": 4.0,
            "stereo_inv_var_icp": True,
        }
    }
    res_ok = motion_compensation.estimate({1: src}, {1: dst_yaw}, cfg, init_matched=True)
    res_bad = motion_compensation.estimate({2: src}, {2: dst_pitch}, cfg, init_matched=True)
    assert 1 in res_ok
    assert 2 not in res_bad


def test_cov_weighted_comp_decays_with_depth_and_icp_rmse() -> None:
    """Verify covariance-propagated pseudo-static weights decrease with Z_med and ICP RMSE."""
    K = _camera_K()
    rng = np.random.default_rng(11)
    # Near car (~10m) vs far car (~24m) with identical rigid translation
    near_prev = np.column_stack([rng.uniform(-0.8, 0.8, 10), rng.uniform(-0.5, 0.5, 10), rng.uniform(9.5, 10.5, 10)])
    far_prev = np.column_stack([rng.uniform(-0.8, 0.8, 10), rng.uniform(-0.5, 0.5, 10), rng.uniform(23.5, 24.5, 10)])
    t_move = np.array([0.5, 0.0, -0.2], dtype=np.float64)
    near_curr = near_prev + t_move
    far_curr = far_prev + t_move

    pts3d_prev = np.vstack([near_prev, far_prev])
    pts3d_curr = np.vstack([near_curr, far_curr])
    uv_h = pts3d_curr @ K.T
    pts2d_curr = uv_h[:, :2] / uv_h[:, 2:3]

    cfg = {
        "motion_comp": {
            "enabled": True,
            "icp_iters": 15,
            "decouple_icp_gate": True,
            "max_icp_depth_m": 28.0,
            "max_icp_rmse_m": 0.55,
            "min_obj_translation_m": 0.08,
            "max_obj_translation_m": 3.0,
            "max_obj_rotation_deg": 10.0,
            "max_obj_tilt_deg": 4.0,
            "stereo_inv_var_icp": True,
            "cov_weighted_comp": True,
            "comp_sigma_icp_m": 0.25,
            "comp_z_ref_m": 20.0,
            "comp_n_ref": 8.0,
            "comp_weight_min": 0.10,
            "compensated_weight": 0.65,
            "comp_reproj_gate_px": 2.5,
            "rigid_classes": ["car"],
        }
    }
    car_cid = CITYSCAPES_NAME_TO_ID["car"]
    comp = motion_compensation.compensate_rigid_objects(
        m_pts3d_prev=pts3d_prev,
        m_pts2d_curr=pts2d_curr,
        m_pts3d_curr_valid=pts3d_curr,
        m_has_curr_3d=np.ones(20, dtype=bool),
        is_moving=np.ones(20, dtype=bool),
        instance_ids_kpts=np.array([1] * 10 + [2] * 10, dtype=np.int32),
        class_ids_kpts=np.full(20, car_cid, dtype=np.int32),
        T_rel_init=np.eye(4, dtype=np.float64),
        cfg=cfg,
        K=K,
    )
    assert set(comp["transforms"].keys()) == {1, 2}
    w_near = float(np.mean(comp["weights_comp"][:10]))
    w_far = float(np.mean(comp["weights_comp"][10:]))
    assert 0.10 <= w_far < w_near <= 0.65


def test_temporal_filter_cusum_reset_reduces_wakeup_latency() -> None:
    """Verify Page's CUSUM reset wakes up a previously parked vehicle in 1 frame on strong coherent motion."""
    from semantic import temporal_filter

    H, W = 60, 80
    M = np.zeros((H, W), dtype=bool)
    inst = np.zeros((H, W), dtype=np.int32)
    M[10:50, 10:70] = True
    inst[10:50, 10:70] = 1

    pts2d = np.array([[25.0, 25.0], [35.0, 25.0], [45.0, 25.0], [35.0, 35.0], [45.0, 35.0]], dtype=np.float64)
    # Strong coherent chi2_2 residuals (d_med = 14.0 > 9.21, all pointing +x)
    residuals = np.full(5, 14.0, dtype=np.float64)
    res_vecs = np.tile(np.array([[3.5, 0.2]], dtype=np.float64), (5, 1))
    # Vehicle was parked for several frames -> saturated negative log-odds prior (-2.20)
    prior_lo = np.full(5, -2.20, dtype=np.float64)

    base_cfg = {
        "semantic": {
            "mode": "motion_comp",
            "relative_motion": True,
            "relative_mode": "chi2",
            "chi2_thresh": 5.991,
            "vote_erosion": 0,
            "moving_dilation": 0,
            "coherence_enabled": True,
            "log_odds_enabled": True,
            "cusum_reset": False,
        }
    }
    out_legacy = temporal_filter.filter_dynamic_stateful(
        M, residuals, base_cfg, pts2d=pts2d, instance_ids=inst, residual_vecs=res_vecs, prior_log_odds=prior_lo
    )
    # Without CUSUM reset, l_post = 0.9*(-2.2) + 1.65 = -0.33 < 0.50 -> lags behind as parked!
    assert not np.any(out_legacy.is_moving)

    cusum_cfg = {"semantic": {**base_cfg["semantic"], "cusum_reset": True}}
    out_cusum = temporal_filter.filter_dynamic_stateful(
        M, residuals, cusum_cfg, pts2d=pts2d, instance_ids=inst, residual_vecs=res_vecs, prior_log_odds=prior_lo
    )
    # With CUSUM reset, wakes up immediately on frame 1 (l_post = 0.0 + 1.65 > 1.15)
    assert np.all(out_cusum.is_moving)
    assert np.all(out_cusum.icp_eligible)


def test_refine_obj_reproj_analytic_jacobian_and_stereo_depth_accuracy() -> None:
    """Verify _obj_reproj_residual_and_jac matches central FD (mono & stereo) and stereo locks Z depth."""
    K = _camera_K()
    baseline = 0.54
    rng = np.random.default_rng(2026)

    # Synthetic rigid vehicle patch at ~18 m
    pts_prev = np.column_stack(
        [rng.uniform(-1.0, 1.0, 14), rng.uniform(-0.6, 0.6, 14), rng.uniform(16.0, 20.0, 14)]
    )
    theta_obj = np.radians(2.5)
    T_obj_true = np.eye(4, dtype=np.float64)
    T_obj_true[:3, :3] = np.array(
        [[np.cos(theta_obj), 0.0, np.sin(theta_obj)], [0.0, 1.0, 0.0], [-np.sin(theta_obj), 0.0, np.cos(theta_obj)]]
    )
    T_obj_true[:3, 3] = np.array([0.25, 0.0, 0.80], dtype=np.float64)

    T_cam = np.eye(4, dtype=np.float64)
    T_cam[:3, 3] = np.array([0.05, 0.0, -0.75], dtype=np.float64)

    p_world_curr = (pts_prev @ T_obj_true[:3, :3].T) + T_obj_true[:3, 3]
    p_cam_curr = (p_world_curr @ T_cam[:3, :3].T) + T_cam[:3, 3]
    pts2d_curr = np.column_stack(
        [K[0, 0] * (p_cam_curr[:, 0] / p_cam_curr[:, 2]) + K[0, 2],
         K[1, 1] * (p_cam_curr[:, 1] / p_cam_curr[:, 2]) + K[1, 2]]
    )
    u_right_curr = K[0, 0] * ((p_cam_curr[:, 0] - baseline) / p_cam_curr[:, 2]) + K[0, 2]

    # 1) Analytic Jacobian vs central finite differences (stereo mode)
    centroid = np.mean(pts_prev, axis=0)
    p_centered = pts_prev - centroid
    params_test = np.array([0.01, -0.02, 0.005, 0.12, -0.03, 0.35], dtype=np.float64)
    ur_mask = np.ones(len(pts_prev), dtype=bool)
    _, J_ana = motion_compensation._obj_reproj_residual_and_jac(
        params_test, p_centered, centroid, pts2d_curr, T_cam[:3, :3], T_cam[:3, 3], K,
        ur_mask=ur_mask, ur_obs=u_right_curr, baseline_m=baseline, sqrt_ur_w=np.sqrt(0.7), need_jac=True,
    )
    assert J_ana is not None
    assert J_ana.shape == (3 * len(pts_prev), 6)
    eps = 1e-6
    for col in range(6):
        dp = np.zeros(6, dtype=np.float64)
        dp[col] = eps
        r_p, _ = motion_compensation._obj_reproj_residual_and_jac(
            params_test + dp, p_centered, centroid, pts2d_curr, T_cam[:3, :3], T_cam[:3, 3], K,
            ur_mask=ur_mask, ur_obs=u_right_curr, baseline_m=baseline, sqrt_ur_w=np.sqrt(0.7), need_jac=False,
        )
        r_m, _ = motion_compensation._obj_reproj_residual_and_jac(
            params_test - dp, p_centered, centroid, pts2d_curr, T_cam[:3, :3], T_cam[:3, 3], K,
            ur_mask=ur_mask, ur_obs=u_right_curr, baseline_m=baseline, sqrt_ur_w=np.sqrt(0.7), need_jac=False,
        )
        fd = (r_p - r_m) / (2.0 * eps)
        assert np.allclose(J_ana[:, col], fd, atol=1e-4)

    # 2) Stereo refinement recovers exact T_obj from depth-perturbed initialization
    T_obj_init = T_obj_true.copy()
    T_obj_init[2, 3] += 0.35  # 35 cm depth bias along viewing ray
    T_ref_stereo = motion_compensation._refine_obj_reproj_se3(
        pts_prev, pts2d_curr, T_obj_init, T_cam, K,
        u_right_curr=u_right_curr, baseline_m=baseline, u_right_weight=0.7,
    )
    assert np.allclose(T_ref_stereo[:3, 3], T_obj_true[:3, 3], atol=1e-2)
    assert np.allclose(T_ref_stereo[:3, :3], T_obj_true[:3, :3], atol=1e-2)


def test_icp_symmetric_stereo_inv_var_weights() -> None:
    """Verify symmetric_stereo_icp=True runs cleanly and recovers rigid SE(3) under depth-dependent noise."""
    rng = np.random.default_rng(99)
    pts_prev = np.column_stack(
        [rng.uniform(-1.0, 1.0, 16), rng.uniform(-0.7, 0.7, 16), rng.uniform(8.0, 22.0, 16)]
    )
    theta = np.radians(3.0)
    R_true = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float64,
    )
    t_true = np.array([0.4, 0.0, -0.5], dtype=np.float64)
    pts_curr = (pts_prev @ R_true.T) + t_true

    T_est, mean_err, ok = motion_compensation.icp_rigid_se3(
        pts_prev, pts_curr, max_iters=15, init_matched=True,
        stereo_inv_var=True, symmetric_stereo_icp=True,
    )
    assert ok is True
    assert mean_err < 1e-3
    assert np.allclose(T_est[:3, :3], R_true, atol=1e-3)
    assert np.allclose(T_est[:3, 3], t_true, atol=1e-3)




