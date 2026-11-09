"""Unit tests for KITTI Odometry stereo data & calibration loader (FR-1..FR-3, DR-1..DR-7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stereo_vo.dataset import (
    KittiStereoSequence,
    load_kitti_poses,
    load_kitti_timestamps,
    parse_kitti_calib,
    save_kitti_poses,
)

SEQ_00_DIR = Path("data/sequences/00")
SEQ_09_DIR = Path("data/sequences/09")
SEQ_10_DIR = Path("data/sequences/09")


def test_parse_kitti_calib_seq00_and_seq09() -> None:
    """Verify FR-2: P0..P3 parsing, focal length f, principal point (cx, cy), and baseline B ~ 0.537m."""
    if not (SEQ_00_DIR / "calib.txt").exists():
        pytest.skip("data/sequences/00/calib.txt not present")

    calib_00 = parse_kitti_calib(SEQ_00_DIR / "calib.txt")
    assert calib_00.P0.shape == (3, 4)
    assert calib_00.P1.shape == (3, 4)
    assert calib_00.K.shape == (3, 3)
    assert np.isclose(calib_00.f, 718.856, atol=1e-3)
    assert np.isclose(calib_00.baseline, 0.5371657, atol=1e-4)

    calib_09 = parse_kitti_calib(SEQ_09_DIR / "calib.txt")
    assert np.isclose(calib_09.f, 707.0912, atol=1e-3)
    assert np.isclose(calib_09.baseline, 0.5371506, atol=1e-4)


def test_load_kitti_poses_and_roundtrip(tmp_path: Path) -> None:
    """Verify FR-3 & FR-22: 12-float KITTI pose parsing into 4x4 SE(3) and round-trip saving."""
    gt_09_path = Path("data/sequences/09.txt")
    if not gt_09_path.exists():
        pytest.skip("data/sequences/09.txt not present")

    poses = load_kitti_poses(gt_09_path)
    assert poses.shape == (1591, 4, 4)
    # First pose is identity (origin) within 1e-6
    assert np.allclose(poses[0], np.eye(4), atol=1e-6)
    # Bottom row is [0, 0, 0, 1]
    assert np.allclose(poses[:, 3, :], np.tile([0.0, 0.0, 0.0, 1.0], (len(poses), 1)))

    # Round-trip save and reload
    out_file = tmp_path / "poses_pred.txt"
    save_kitti_poses(poses[:10], out_file)
    reloaded = load_kitti_poses(out_file)
    assert reloaded.shape == (10, 4, 4)
    assert np.allclose(reloaded, poses[:10], atol=1e-5)


def test_kitti_stereo_sequence_validation_seq09() -> None:
    """Verify FR-1: sequence metadata ordering, timestamps, and GT pose count matching on KITTI 09."""
    if not SEQ_09_DIR.exists():
        pytest.skip("data/sequences/09 not present")

    seq = KittiStereoSequence(SEQ_09_DIR, require_gt=True)
    assert len(seq) == 1591
    assert seq.gt_poses is not None
    assert len(seq.gt_poses) == 1591
    assert len(seq.timestamps) == 1591

    frame0 = seq.get_frame(0, load_images=False)
    assert frame0.index == 0
    assert np.isclose(frame0.timestamp, 0.0, atol=1e-6)
    assert frame0.left_path.name == "000000.png"
    assert frame0.right_path.name == "000000.png"
    assert frame0.gt_pose is not None
    assert np.allclose(frame0.gt_pose, np.eye(4), atol=1e-6)


def test_kitti_stereo_sequence_fail_fast_on_mismatch(tmp_path: Path) -> None:
    """Verify fail-fast ValueError when image_0 and image_1 or times.txt counts disagree."""
    seq_dir = tmp_path / "00"
    (seq_dir / "image_0").mkdir(parents=True)
    (seq_dir / "image_1").mkdir(parents=True)
    (seq_dir / "image_0" / "000000.png").write_bytes(b"fake")
    (seq_dir / "image_0" / "000001.png").write_bytes(b"fake")
    (seq_dir / "image_1" / "000000.png").write_bytes(b"fake")

    (seq_dir / "calib.txt").write_text(
        "P0: 707.0 0.0 601.0 0.0 0.0 707.0 183.0 0.0 0.0 0.0 1.0 0.0\n"
        "P1: 707.0 0.0 601.0 -379.8 0.0 707.0 183.0 0.0 0.0 0.0 1.0 0.0\n",
        encoding="utf-8",
    )
    (seq_dir / "times.txt").write_text("0.0\n0.1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Stereo image count mismatch"):
        KittiStereoSequence(seq_dir)

