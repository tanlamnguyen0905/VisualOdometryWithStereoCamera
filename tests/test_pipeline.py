"""Unit and integration tests for the end-to-end StereoVOPipeline and overlays.

Verifies:
- `StereoVOPipeline.step()` frame streaming and `StereoVOPipeline.run()` artifact export
  (`poses_pred.txt`, `metrics.json`, `per_frame.csv`, `config.yaml`, `run.log`).
- `render_feature_overlay` and `align_poses_for_plot` in `evaluation/trajectory_visualization.py`.
- Semantic segmenter integration and real 5-frame smoke run on `data/sequences/09` (if present).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evaluation.trajectory_visualization import align_poses_for_plot, render_feature_overlay
from main import load_config
from stereo_vo.dataset import KittiStereoSequence, StereoCalibration, StereoFramePair
from stereo_vo.pipeline import (
    KP_GEOMETRIC_OUTLIER,
    KP_STATIC_INLIER,
    StereoVOPipeline,
)


class _DummySequence:
    """Lightweight synthetic stereo sequence for deterministic unit testing."""

    def __init__(self, num_frames: int = 4) -> None:
        P0 = np.array(
            [
                [700.0, 0.0, 160.0, 0.0],
                [0.0, 700.0, 120.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        P1 = np.array(
            [
                [700.0, 0.0, 160.0, -378.0],
                [0.0, 700.0, 120.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.calib = StereoCalibration(
            P0=P0,
            P1=P1,
            P2=None,
            P3=None,
            K=P0[:, :3].copy(),
            f=700.0,
            fy=700.0,
            cx=160.0,
            cy=120.0,
            baseline=0.54,
        )
        self.num_frames = num_frames
        self.poses_gt = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], num_frames, axis=0)
        for i in range(num_frames):
            self.poses_gt[i, 2, 3] = float(i) * 0.5

        rng = np.random.default_rng(123)
        self._base_img = rng.integers(30, 220, size=(240, 320), dtype=np.uint8)

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int) -> StereoFramePair:
        img_l = np.roll(self._base_img, shift=idx * 2, axis=1)
        img_r = np.roll(img_l, shift=-12, axis=1)
        return StereoFramePair(
            index=idx,
            timestamp=float(idx) * 0.1,
            left_img=img_l,
            right_img=img_r,
            gt_pose=self.poses_gt[idx],
        )


def test_pipeline_step_and_run_artifacts(tmp_path: Path) -> None:
    """Verify StereoVOPipeline.run() exports trajectory artifacts and reproducibility metadata."""
    import json

    seq = _DummySequence(num_frames=4)
    cfg = load_config(Path("configs/baseline.yaml"))

    pipeline = StereoVOPipeline(sequence=seq, cfg=cfg, start_frame=0, end_frame=4)  # type: ignore[arg-type]
    summary = pipeline.run(output_dir=tmp_path)

    assert summary.poses_pred.shape == (4, 4, 4)
    assert len(summary.per_frame_records) == 4
    assert (tmp_path / "poses_pred.txt").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "per_frame.csv").exists()
    assert (tmp_path / "config.yaml").exists()
    assert (tmp_path / "run.log").exists()

    saved_metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    for key in ("git_commit", "config_sha256", "seed", "aligned_with_scale", "hardware", "package_versions", "timestamp_utc"):
        assert key in saved_metrics, f"Missing reproducibility key {key!r} in metrics.json"
    for rt_key in ("mean_ms", "median_ms", "p95_ms", "std_ms", "fps", "breakdown"):
        assert rt_key in saved_metrics["runtime"], f"Missing runtime key {rt_key!r}"
    assert "Git Commit:" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_render_feature_overlay_and_align() -> None:
    """Verify render_feature_overlay produces a valid RGB uint8 image and align_poses_for_plot aligns trajectories."""
    gray = np.full((100, 150), 128, dtype=np.uint8)
    pts_curr = np.array([[30.0, 40.0], [60.0, 50.0]], dtype=np.float64)
    pts_prev = pts_curr - 2.0
    status = np.array([KP_STATIC_INLIER, KP_GEOMETRIC_OUTLIER], dtype=np.int32)

    rgb = render_feature_overlay(
        image_left=gray,
        pts_2d_matched=pts_curr,
        kp_status=status,
        pts_2d_prev=pts_prev,
        show_trails=True,
    )
    assert rgb.shape == (100, 150, 3)
    assert rgb.dtype == np.uint8

    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 5, axis=0)
    for i in range(5):
        poses[i, 2, 3] = float(i)
    pred_xyz, gt_xyz = align_poses_for_plot(poses, poses, align="se3")
    assert pred_xyz.shape == (5, 3)
    assert gt_xyz is not None and np.allclose(pred_xyz, gt_xyz)


@pytest.mark.skipif(
    not Path("data/sequences/09/image_0").exists(),
    reason="KITTI sequence 09 not present in data/sequences/09",
)
def test_real_kitti_09_short_slice(tmp_path: Path) -> None:
    """Smoke test M1 baseline on 5 frames of real KITTI sequence 09."""
    seq = KittiStereoSequence(Path("data/sequences/09"))
    cfg = load_config(Path("configs/baseline.yaml"))
    pipeline = StereoVOPipeline(sequence=seq, cfg=cfg, start_frame=0, end_frame=5)
    summary = pipeline.run(output_dir=tmp_path)

    assert len(summary.poses_pred) == 5
    assert "rmse" in summary.metrics["ate"]
    assert np.isfinite(summary.metrics["ate"]["rmse"])


def test_pipeline_with_semantic_segmenter(tmp_path: Path) -> None:
    """Verify StereoVOPipeline integrates SemanticSegmenter, dynamic masks, and per-frame telemetry."""
    from semantic.segmentation import CITYSCAPES_NAME_TO_ID, SegmentationResult

    class _FakeSegmenter:
        def segment(self, image: np.ndarray, frame_idx: int | None = None) -> SegmentationResult:
            h, w = image.shape[:2]
            labels = np.full((h, w), CITYSCAPES_NAME_TO_ID["road"], dtype=np.uint8)
            conf = np.full((h, w), 0.90, dtype=np.float32)
            # Dynamic car patch in center
            labels[60:120, 100:180] = CITYSCAPES_NAME_TO_ID["car"]
            conf[60:120, 100:180] = 0.85
            inst = np.zeros((h, w), dtype=np.int32)
            inst[60:120, 100:180] = 1
            return SegmentationResult(
                labels=labels,
                confidence=conf,
                instance_ids=inst,
                latency_ms=5.0,
                source="online",
                skipped=False,
                num_instances=1,
            )

    seq = _DummySequence(num_frames=4)
    cfg = load_config(Path("configs/hard_temporal.yaml"))
    pipeline = StereoVOPipeline(
        sequence=seq,  # type: ignore[arg-type]
        cfg=cfg,
        start_frame=0,
        end_frame=4,
        segmenter=_FakeSegmenter(),
    )

    frames = list(pipeline.step())
    assert len(frames) == 4
    for fr in frames:
        assert fr.semantic_labels is not None
        assert fr.dynamic_mask is not None and fr.dynamic_mask.any()
        assert fr.p_dyn is not None
        assert fr.mask_ratio > 0.0
        assert not fr.semantic_skipped
        assert "t_seg" in fr.runtime_ms

    summary = pipeline.run(output_dir=tmp_path)
    assert "mean_seg_ms" in summary.metrics["runtime"]
    assert summary.per_frame_records[0]["mask_ratio"] > 0.0
    assert (tmp_path / "per_frame.csv").exists()


def test_render_feature_overlay_with_semantic_blending() -> None:
    """Verify render_feature_overlay alpha-blends Cityscapes labels and dynamic mask M(x,y)."""
    gray = np.full((100, 150), 120, dtype=np.uint8)
    labels = np.full((100, 150), 255, dtype=np.uint8)
    labels[50:100, :] = 0  # road
    labels[20:50, 40:90] = 13  # car
    dyn_mask = labels == 13

    pts_curr = np.array([[20.0, 80.0]], dtype=np.float64)
    status = np.array([KP_STATIC_INLIER], dtype=np.int32)

    rgb_plain = render_feature_overlay(gray, pts_curr, status, show_trails=False)
    rgb_blend = render_feature_overlay(
        gray,
        pts_curr,
        status,
        show_trails=False,
        semantic_labels=labels,
        dynamic_mask=dyn_mask,
        mask_alpha=0.4,
    )
    assert rgb_blend.shape == (100, 150, 3) and rgb_blend.dtype == np.uint8
    # Dynamic car region should be tinted strongly toward red (R > G, R > B)
    car_px = rgb_blend[35, 65]
    assert int(car_px[0]) > int(car_px[1]) + 20
    # Unlabeled sky region should remain unchanged
    np.testing.assert_array_equal(rgb_blend[5, 5], rgb_plain[5, 5])
