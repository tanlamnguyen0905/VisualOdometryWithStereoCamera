"""KITTI Odometry stereo dataset, calibration, and ground-truth pose loader.

Implements:
    - FR-1: Rectified stereo sequence loading ordered by times.txt
    - FR-2: Calibration parsing (P0..P3 -> K, f, cx, cy, baseline B)
    - FR-3: Ground-truth pose parsing (N x 12 floats -> N x 4 x 4 SE(3))
    - FR-22: Saving predicted SE(3) poses in KITTI 12-float format
    - DR-1..DR-7: Support for data/sequences/<seq> and single-sequence layouts

Spec reference: docs/PROJECT_DEFINITION.md §3.3 & §5.1
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - fallback when opencv not yet installed
    cv2 = None  # type: ignore[assignment]


@dataclass(frozen=True)
class StereoCalibration:
    """Rectified stereo camera calibration parameters (FR-2, DR-3).

    Attributes:
        P0: 3x4 projection matrix for left grayscale camera (cam0).
        P1: 3x4 projection matrix for right grayscale camera (cam1).
        P2: Optional 3x4 projection matrix for left color camera (cam2).
        P3: Optional 3x4 projection matrix for right color camera (cam3).
        K: 3x3 intrinsic matrix of the reference camera (P0[:, :3]).
        f: Horizontal focal length fx in pixels (P0[0, 0]).
        fy: Vertical focal length fy in pixels (P0[1, 1]).
        cx: Principal point x-coordinate in pixels (P0[0, 2]).
        cy: Principal point y-coordinate in pixels (P0[1, 2]).
        baseline: Stereo baseline B in meters, computed as (P0[0,3] - P1[0,3]) / f.
    """

    P0: np.ndarray
    P1: np.ndarray
    P2: Optional[np.ndarray]
    P3: Optional[np.ndarray]
    K: np.ndarray
    f: float
    fy: float
    cx: float
    cy: float
    baseline: float


def parse_kitti_calib(calib_path: Path | str) -> StereoCalibration:
    """Parse KITTI calibration file (P0..P3 3x4 matrices) and derive stereo intrinsics (FR-2).

    Args:
        calib_path: Path to KITTI `calib.txt`.

    Returns:
        Populated `StereoCalibration` instance with `K, f, cx, cy, baseline`.

    Raises:
        FileNotFoundError: If `calib_path` does not exist.
        ValueError: If `P0` or `P1` is missing, malformed, or yields non-positive baseline.
    """
    path = Path(calib_path)
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    mats: dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as f_in:
        for line_num, raw_line in enumerate(f_in, start=1):
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            key, val_str = line.split(":", 1)
            key = key.strip()
            vals = [float(x) for x in val_str.strip().split()]
            if len(vals) != 12:
                raise ValueError(
                    f"Malformed calibration matrix '{key}' at {path}:{line_num} "
                    f"(expected 12 floats, got {len(vals)})"
                )
            mats[key] = np.array(vals, dtype=np.float64).reshape(3, 4)

    if "P0" not in mats or "P1" not in mats:
        raise ValueError(f"calib.txt at {path} must contain at least P0 and P1 (found {list(mats.keys())})")

    P0 = mats["P0"]
    P1 = mats["P1"]
    P2 = mats.get("P2")
    P3 = mats.get("P3")

    K = P0[:, :3].copy()
    fx = float(P0[0, 0])
    fy = float(P0[1, 1])
    cx = float(P0[0, 2])
    cy = float(P0[1, 2])

    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Invalid focal length fx={fx}, fy={fy} in {path}")

    # DR-3: B = (P0[0,3] - P1[0,3]) / f
    baseline = float((P0[0, 3] - P1[0, 3]) / fx)
    if baseline <= 0.0:
        raise ValueError(f"Invalid non-positive stereo baseline B={baseline:.6f}m in {path}")

    return StereoCalibration(
        P0=P0,
        P1=P1,
        P2=P2,
        P3=P3,
        K=K,
        f=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=baseline,
    )


def load_kitti_timestamps(times_path: Path | str) -> np.ndarray:
    """Load frame timestamps (in seconds) from KITTI `times.txt` (FR-1).

    Args:
        times_path: Path to `times.txt`.

    Returns:
        1-D float64 NumPy array of shape `(N,)` with monotonically non-decreasing timestamps.

    Raises:
        FileNotFoundError: If `times_path` does not exist.
        ValueError: If timestamps are empty or not monotonically non-decreasing.
    """
    path = Path(times_path)
    if not path.exists():
        raise FileNotFoundError(f"Timestamps file not found: {path}")

    raw = path.read_text(encoding="utf-8").strip().split()
    if not raw:
        raise ValueError(f"Timestamps file is empty: {path}")

    times = np.array([float(x) for x in raw], dtype=np.float64)
    if np.any(np.diff(times) < -1e-9):
        raise ValueError(f"Timestamps in {path} are not monotonically non-decreasing")
    return times


def load_kitti_poses(poses_path: Path | str, zero_origin: bool = False) -> np.ndarray:
    """Parse KITTI ground-truth or predicted poses (`N` lines of 12 floats) into `SE(3)` `4x4` matrices (FR-3).

    Args:
        poses_path: Path to `<seq>.txt` or `poses.txt`.
        zero_origin: If True, left-multiply all poses by `T_0^-1` so `T_0 == I` exactly.

    Returns:
        Float64 NumPy array of shape `(N, 4, 4)` representing `SE(3)` camera poses in `cam0` frame.

    Raises:
        FileNotFoundError: If `poses_path` does not exist.
        ValueError: If any line does not contain 12 floats or file is empty.
    """
    path = Path(poses_path)
    if not path.exists():
        raise FileNotFoundError(f"Poses file not found: {path}")

    poses_list: list[np.ndarray] = []
    with path.open("r", encoding="utf-8") as f_in:
        for line_num, raw_line in enumerate(f_in, start=1):
            line = raw_line.strip()
            if not line:
                continue
            vals = [float(x) for x in line.split()]
            if len(vals) != 12:
                raise ValueError(
                    f"Malformed pose at {path}:{line_num} (expected 12 floats, got {len(vals)})"
                )
            T = np.eye(4, dtype=np.float64)
            T[:3, :4] = np.array(vals, dtype=np.float64).reshape(3, 4)
            poses_list.append(T)

    if not poses_list:
        raise ValueError(f"Poses file is empty: {path}")

    poses = np.stack(poses_list, axis=0)
    if zero_origin:
        T0_inv = np.linalg.inv(poses[0])
        poses = np.einsum("ij,njk->nik", T0_inv, poses)
    return poses


def save_kitti_poses(poses: Sequence[np.ndarray] | np.ndarray, out_path: Path | str) -> None:
    """Write `SE(3)` `4x4` (or `3x4`) poses to disk in KITTI 12-float format (FR-22, IR-3).

    Args:
        poses: Array or sequence of `(4, 4)` or `(3, 4)` pose matrices.
        out_path: Destination file path (e.g. `experiments/<run_id>/poses_pred.txt`).

    Raises:
        ValueError: If pose matrices do not have shape `(4, 4)` or `(3, 4)`.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] not in (3, 4) or arr.shape[2] != 4:
        raise ValueError(f"Expected poses shape (N, 4, 4) or (N, 3, 4), got {arr.shape}")

    with path.open("w", encoding="utf-8") as f_out:
        for T in arr:
            row = T[:3, :4].reshape(-1)
            f_out.write(" ".join(f"{v:.6e}" for v in row) + "\n")


@dataclass(frozen=True)
class StereoFramePair:
    """Single stereo frame record yielded by `KittiStereoSequence`.

    Attributes:
        index: Frame index in the sequence (`0..N-1`).
        timestamp: Timestamp in seconds from `times.txt`.
        left_path: Path to `image_0/<frame>.png`.
        right_path: Path to `image_1/<frame>.png`.
        left_img: Loaded left image (`H x W` uint8 if grayscale, else `H x W x 3`), or None if `load_images=False`.
        right_img: Loaded right image, or None if `load_images=False`.
        gt_pose: Ground-truth `4x4` `SE(3)` pose if available, else None.
    """

    index: int
    timestamp: float
    left_path: Path = Path("")
    right_path: Path = Path("")
    left_img: Optional[np.ndarray] = None
    right_img: Optional[np.ndarray] = None
    gt_pose: Optional[np.ndarray] = None

    @property
    def image_left(self) -> Optional[np.ndarray]:
        return self.left_img

    @property
    def image_right(self) -> Optional[np.ndarray]:
        return self.right_img

    @property
    def pose_gt(self) -> Optional[np.ndarray]:
        return self.gt_pose


class KittiStereoSequence:
    """KITTI Odometry rectified stereo sequence loader (FR-1..FR-3, DR-1..DR-7).

    Supports:
        1. Explicit sequence directory: `data/sequences/09` (with GT at `data/sequences/09.txt` or `09/poses.txt`)
        2. Dataset root directory: `data` (resolves `data/sequences/<default_seq>` or flat `data/image_0`)
    """

    def __init__(
        self,
        seq_path: Path | str,
        default_seq: str = "00",
        require_gt: bool = False,
        zero_origin: bool = False,
    ) -> None:
        """Initialize and validate a KITTI stereo sequence without loading all images into RAM.

        Args:
            seq_path: Path to sequence directory (`data/sequences/09`) or dataset root (`data`).
            default_seq: Sequence ID used when `seq_path` points to dataset root `data/`.
            require_gt: If True, raise `FileNotFoundError` when ground-truth poses are missing.
            zero_origin: If True, normalize ground-truth poses so `T_0 == I` exactly.

        Raises:
            FileNotFoundError: If required directories/files (`image_0`, `image_1`, `calib.txt`, `times.txt`) are missing.
            ValueError: If image counts, timestamps count, or GT pose count do not match.
        """
        raw_path = Path(seq_path).resolve()
        if (raw_path / "image_0").is_dir() and (raw_path / "image_1").is_dir():
            self.seq_dir = raw_path
            self.seq_id = raw_path.name
        elif (raw_path / "sequences" / default_seq / "image_0").is_dir():
            self.seq_dir = raw_path / "sequences" / default_seq
            self.seq_id = default_seq
        else:
            raise FileNotFoundError(
                f"Could not locate KITTI stereo directories (image_0/image_1) under {raw_path}"
            )

        self.image_0_dir = self.seq_dir / "image_0"
        self.image_1_dir = self.seq_dir / "image_1"
        self.calib_path = (
            self.seq_dir / "calib.txt"
            if (self.seq_dir / "calib.txt").exists()
            else self.seq_dir.parent.parent / "calib.txt"
        )
        self.times_path = self.seq_dir / "times.txt"

        # Locate ground-truth poses: data/sequences/<seq>.txt or <seq_dir>/poses.txt
        sibling_gt = self.seq_dir.parent / f"{self.seq_id}.txt"
        local_gt = self.seq_dir / "poses.txt"
        parent_poses_gt = self.seq_dir.parent.parent / "poses" / f"{self.seq_id}.txt"
        if sibling_gt.exists():
            self.poses_path: Optional[Path] = sibling_gt
        elif local_gt.exists():
            self.poses_path = local_gt
        elif parent_poses_gt.exists():
            self.poses_path = parent_poses_gt
        else:
            self.poses_path = None

        if require_gt and self.poses_path is None:
            raise FileNotFoundError(
                f"Ground-truth poses required but not found for sequence '{self.seq_id}' "
                f"(checked {sibling_gt} and {local_gt})"
            )

        # Load metadata & calibration
        self.calib: StereoCalibration = parse_kitti_calib(self.calib_path)
        self.timestamps: np.ndarray = load_kitti_timestamps(self.times_path)
        self.left_paths: list[Path] = sorted(self.image_0_dir.glob("*.png"))
        self.right_paths: list[Path] = sorted(self.image_1_dir.glob("*.png"))

        # Fail-fast count assertions (PROJECT_DEFINITION.md §7)
        n_left = len(self.left_paths)
        n_right = len(self.right_paths)
        n_times = len(self.timestamps)
        if n_left == 0:
            raise ValueError(f"No PNG images found in {self.image_0_dir}")
        if n_left != n_right:
            raise ValueError(
                f"Stereo image count mismatch in {self.seq_dir}: "
                f"len(image_0)={n_left} != len(image_1)={n_right}"
            )
        if n_left != n_times:
            raise ValueError(
                f"Timestamp count mismatch in {self.seq_dir}: "
                f"len(image_0)={n_left} != len(times)={n_times}"
            )

        # Verify 1-to-1 filename correspondence between left and right cameras
        for lp, rp in zip(self.left_paths, self.right_paths):
            if lp.name != rp.name:
                raise ValueError(
                    f"Stereo filename mismatch in {self.seq_dir}: {lp.name} != {rp.name}"
                )

        self.gt_poses: Optional[np.ndarray] = None
        if self.poses_path is not None:
            self.gt_poses = load_kitti_poses(self.poses_path, zero_origin=zero_origin)
            if len(self.gt_poses) != n_left:
                raise ValueError(
                    f"Ground-truth pose count mismatch in {self.poses_path}: "
                    f"len(poses)={len(self.gt_poses)} != len(images)={n_left}"
                )

    def __len__(self) -> int:
        """Return total number of stereo frames in the sequence."""
        return len(self.left_paths)

    def __getitem__(self, index: int) -> StereoFramePair:
        """Allow subscript indexing sequence[idx]."""
        return self.get_frame(index, load_images=True)

    @property
    def poses_gt(self) -> Optional[np.ndarray]:
        """Alias for gt_poses."""
        return self.gt_poses

    def load_image_pair(self, index: int, grayscale: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Load the rectified `(left, right)` stereo image pair at `index`.

        Args:
            index: Frame index in `[0, len(self) - 1]`.
            grayscale: If True, load single-channel `H x W` uint8 images; else BGR `H x W x 3`.

        Returns:
            Tuple `(left_img, right_img)` as NumPy uint8 arrays with identical `(H, W)` dimensions.

        Raises:
            IndexError: If `index` is out of range.
            RuntimeError: If `cv2` is unavailable or image reading fails.
            ValueError: If left and right image dimensions do not match.
        """
        if index < 0 or index >= len(self):
            raise IndexError(f"Frame index {index} out of range [0, {len(self) - 1}]")
        if cv2 is None:
            raise RuntimeError("opencv-python (cv2) is required to load PNG images")

        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        left_path = self.left_paths[index]
        right_path = self.right_paths[index]

        left_img = cv2.imread(str(left_path), flag)
        right_img = cv2.imread(str(right_path), flag)
        if left_img is None:
            raise RuntimeError(f"Failed to decode left stereo image: {left_path}")
        if right_img is None:
            raise RuntimeError(f"Failed to decode right stereo image: {right_path}")
        if left_img.shape != right_img.shape:
            raise ValueError(
                f"Stereo image shape mismatch at frame {index}: "
                f"{left_img.shape} != {right_img.shape}"
            )
        return left_img, right_img

    def get_frame(
        self,
        index: int,
        load_images: bool = True,
        grayscale: bool = True,
    ) -> StereoFramePair:
        """Retrieve a `StereoFramePair` record for frame `index`.

        Args:
            index: Frame index in `[0, len(self) - 1]`.
            load_images: Whether to decode the PNG images from disk.
            grayscale: Whether to decode images in grayscale when `load_images=True`.

        Returns:
            `StereoFramePair` containing paths, timestamp, optional images, and optional GT pose.
        """
        if index < 0 or index >= len(self):
            raise IndexError(f"Frame index {index} out of range [0, {len(self) - 1}]")

        left_img: Optional[np.ndarray] = None
        right_img: Optional[np.ndarray] = None
        if load_images:
            left_img, right_img = self.load_image_pair(index, grayscale=grayscale)

        gt_pose = self.gt_poses[index].copy() if self.gt_poses is not None else None
        return StereoFramePair(
            index=index,
            timestamp=float(self.timestamps[index]),
            left_path=self.left_paths[index],
            right_path=self.right_paths[index],
            left_img=left_img,
            right_img=right_img,
            gt_pose=gt_pose,
        )

    def iter_frames(
        self,
        start: int = 0,
        end: Optional[int] = None,
        load_images: bool = True,
        grayscale: bool = True,
    ) -> Iterator[StereoFramePair]:
        """Iterate over stereo frames in `[start, end)` timestamp order.

        Args:
            start: Inclusive start frame index.
            end: Exclusive end frame index (defaults to `len(self)`).
            load_images: Whether to decode PNG images from disk.
            grayscale: Whether to decode images in grayscale.

        Yields:
            `StereoFramePair` instances in chronological order.
        """
        stop = len(self) if end is None else min(end, len(self))
        for idx in range(max(0, start), stop):
            yield self.get_frame(idx, load_images=load_images, grayscale=grayscale)

