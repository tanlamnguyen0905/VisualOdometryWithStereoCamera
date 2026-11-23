"""Feature extraction module with SuperPoint / ORB / SIFT and Saliency-Guided Sampling.

Implements FR-4 & FR-5 (docs/PROJECT_DEFINITION.md §4.1 & §5.1).
"""

from __future__ import annotations

import threading
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from stereo_vo.saliency import compute_gradient_magnitude, rho, saliency_weighted_nms

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

_THREAD_LOCAL = threading.local()


def _get_cached_detector(
    det_name: str,
    candidate_budget: int,
    scale_factor: float,
    nlevels: int,
) -> Any:
    """Return a thread-local cached OpenCV ORB/SIFT detector to avoid per-frame reallocation."""
    cache: dict[tuple[Any, ...], Any] = getattr(_THREAD_LOCAL, "detectors", None)  # type: ignore[assignment]
    if cache is None:
        cache = {}
        _THREAD_LOCAL.detectors = cache

    if det_name == "sift" and hasattr(cv2, "SIFT_create"):
        key = ("sift", int(candidate_budget))
        det = cache.get(key)
        if det is None:
            det = cv2.SIFT_create(nfeatures=int(candidate_budget))
            cache[key] = det
        return det

    fast_thresh = 10 if det_name == "superpoint" else 15
    key = ("orb", int(candidate_budget), float(scale_factor), int(nlevels), fast_thresh)
    det = cache.get(key)
    if det is None:
        det = cv2.ORB_create(
            nfeatures=int(candidate_budget),
            scaleFactor=float(scale_factor),
            nlevels=int(nlevels),
            edgeThreshold=15,
            fastThreshold=fast_thresh,
        )
        cache[key] = det
    return det


def _empty_features(det_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if det_name == "sift" and cv2 is not None and hasattr(cv2, "SIFT_create"):
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 128), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
        )
    return (
        np.empty((0, 2), dtype=np.float64),
        np.empty((0, 32), dtype=np.uint8),
        np.empty((0,), dtype=np.float64),
    )


def _extract_opencv_features(
    gray: np.ndarray,
    detector_type: str,
    candidate_budget: int,
    scale_factor: float,
    nlevels: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract candidate keypoints and descriptors using cached OpenCV ORB or SIFT."""
    if cv2 is None:
        raise RuntimeError("opencv-python (cv2) is required for feature extraction")

    det_name = detector_type.lower().strip()
    detector = _get_cached_detector(det_name, candidate_budget, scale_factor, nlevels)
    kps, desc = detector.detectAndCompute(gray, None)
    if not kps or desc is None:
        return _empty_features(det_name)

    pts = np.array([kp.pt for kp in kps], dtype=np.float64)
    scores = np.array([kp.response for kp in kps], dtype=np.float64)
    if det_name == "sift" and hasattr(cv2, "SIFT_create"):
        return pts, desc.astype(np.float32), scores
    return pts, desc, scores


def extract(
    img: np.ndarray,
    cfg: Mapping[str, Any],
    P_dyn: Optional[np.ndarray] = None,
    use_saliency: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract keypoints, descriptors, and scores from an image with optional saliency sampling (FR-4, FR-5).

    Contract (`PROJECT_DEFINITION.md §5.3 IR-4`):
        `extract(img, cfg) -> (kpts, desc, scores)`

    Args:
        img: Input image (`H x W` uint8 grayscale or `H x W x 3` BGR).
        cfg: Full YAML configuration dict or `feature` sub-dict.
        P_dyn: Optional `(H, W)` float32 dynamic probability map in `[0, 1]` for saliency sampling.
        use_saliency: Optional override to force-enable or force-disable saliency sampling
            (e.g., `False` for the right stereo image when `P_dyn` is only available on left).

    Returns:
        Tuple `(kpts_xy, descriptors, scores)` where:
            - `kpts_xy`: `(K, 2)` float64 pixel coordinates `(u, v)`
            - `descriptors`: `(K, D)` feature descriptors
            - `scores`: `(K,)` float64 keypoint scores
    """
    arr = np.asarray(img)
    if arr.ndim == 3:
        if cv2 is not None:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            gray = arr.mean(axis=2).astype(np.uint8)
    else:
        gray = arr if arr.dtype == np.uint8 else arr.astype(np.uint8)

    feat_cfg = cfg.get("feature", cfg) if isinstance(cfg, Mapping) else {}
    sal_cfg = cfg.get("saliency", {}) if isinstance(cfg, Mapping) else {}

    detector_type = str(feat_cfg.get("type", "orb")).lower().strip()
    if detector_type not in ("superpoint", "orb", "sift"):
        raise ValueError(f"Unsupported feature.type={detector_type!r}; expected superpoint|orb|sift")

    nfeatures = int(feat_cfg.get("nfeatures", 2000))
    scale_factor = float(feat_cfg.get("scaleFactor", 1.2))
    nlevels = int(feat_cfg.get("nlevels", 8))
    nms_radius = int(feat_cfg.get("nms_radius", 4))

    if use_saliency is None:
        saliency_enabled = bool(sal_cfg.get("enabled", False)) or (P_dyn is not None)
    else:
        saliency_enabled = bool(use_saliency)

    if saliency_enabled:
        if cv2 is None:
            raise RuntimeError("opencv-python (cv2) is required for feature extraction")
        # Detect 2.5x candidates first, filter via saliency NMS, then compute descriptors ONLY for kept points.
        candidate_budget = int(nfeatures * 2.5)
        detector = _get_cached_detector(detector_type, candidate_budget, scale_factor, nlevels)
        kps = detector.detect(gray, None)
        if not kps:
            return _empty_features(detector_type)

        pts_cand = np.array([kp.pt for kp in kps], dtype=np.float64)
        scores_cand = np.array([kp.response for kp in kps], dtype=np.float64)

        grad_map = compute_gradient_magnitude(gray)
        sal_map = rho(P_dyn=P_dyn, grad=grad_map, cfg=cfg)
        keep_idx = saliency_weighted_nms(
            kpts_xy=pts_cand,
            scores=scores_cand,
            saliency_map=sal_map,
            nfeatures=nfeatures,
            nms_radius=nms_radius,
        )
        if len(keep_idx) == 0:
            return _empty_features(detector_type)

        kps_kept = [kps[int(i)] for i in keep_idx]
        kps_final, desc = detector.compute(gray, kps_kept)
        if not kps_final or desc is None:
            return _empty_features(detector_type)

        pts_final = np.array([kp.pt for kp in kps_final], dtype=np.float64)
        scores_final = np.array([kp.response for kp in kps_final], dtype=np.float64)
        if detector_type == "sift" and hasattr(cv2, "SIFT_create"):
            return pts_final, desc.astype(np.float32), scores_final
        return pts_final, desc, scores_final

    kpts_xy, desc, scores = _extract_opencv_features(
        gray=gray,
        detector_type=detector_type,
        candidate_budget=nfeatures,
        scale_factor=scale_factor,
        nlevels=nlevels,
    )

    if len(kpts_xy) > nfeatures:
        top_idx = np.argsort(-scores)[:nfeatures]
        return kpts_xy[top_idx], desc[top_idx], scores[top_idx]

    return kpts_xy, desc, scores
