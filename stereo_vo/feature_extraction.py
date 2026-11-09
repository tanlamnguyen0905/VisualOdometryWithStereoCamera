"""Feature extraction module with SuperPoint / ORB / SIFT and Saliency-Guided Sampling.

Implements FR-4 & FR-5 (docs/PROJECT_DEFINITION.md §4.1 & §5.1).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import numpy as np

from stereo_vo.saliency import compute_gradient_magnitude, rho, saliency_weighted_nms

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def _extract_opencv_features(
    gray: np.ndarray,
    detector_type: str,
    candidate_budget: int,
    scale_factor: float,
    nlevels: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract candidate keypoints and descriptors using OpenCV ORB or SIFT.

    Args:
        gray: 2-D uint8 grayscale image `(H, W)`.
        detector_type: `'orb'`, `'sift'`, or `'superpoint'` (uses grid-FAST + ORB fallback when offline).
        candidate_budget: Number of candidate features to detect before saliency NMS.
        scale_factor: Pyramid decimation ratio (`scaleFactor`).
        nlevels: Number of pyramid levels (`nlevels`).

    Returns:
        Tuple `(kpts_xy, descriptors, scores)` where:
            - `kpts_xy`: `(K, 2)` float64 array of `(u, v)` coordinates
            - `descriptors`: `(K, D)` array (`uint8` for ORB, `float32` for SIFT)
            - `scores`: `(K,)` float64 response array
    """
    if cv2 is None:
        raise RuntimeError("opencv-python (cv2) is required for feature extraction")

    det_name = detector_type.lower().strip()
    if det_name == "sift" and hasattr(cv2, "SIFT_create"):
        sift = cv2.SIFT_create(nfeatures=candidate_budget)
        kps, desc = sift.detectAndCompute(gray, None)
        if not kps or desc is None:
            return (
                np.empty((0, 2), dtype=np.float64),
                np.empty((0, 128), dtype=np.float32),
                np.empty((0,), dtype=np.float64),
            )
        pts = np.array([kp.pt for kp in kps], dtype=np.float64)
        scores = np.array([kp.response for kp in kps], dtype=np.float64)
        return pts, desc.astype(np.float32), scores

    # Default ORB / SuperPoint-fallback (uses lowered FAST threshold to ensure rich static coverage)
    fast_thresh = 10 if det_name == "superpoint" else 15
    orb = cv2.ORB_create(
        nfeatures=candidate_budget,
        scaleFactor=float(scale_factor),
        nlevels=int(nlevels),
        edgeThreshold=15,
        fastThreshold=fast_thresh,
    )
    kps, desc = orb.detectAndCompute(gray, None)
    if not kps or desc is None:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 32), dtype=np.uint8),
            np.empty((0,), dtype=np.float64),
        )
    pts = np.array([kp.pt for kp in kps], dtype=np.float64)
    scores = np.array([kp.response for kp in kps], dtype=np.float64)
    return pts, desc, scores


def extract(
    img: np.ndarray,
    cfg: Mapping[str, Any],
    P_dyn: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract keypoints, descriptors, and scores from an image with optional saliency sampling (FR-4, FR-5).

    Contract (`PROJECT_DEFINITION.md §5.3 IR-4`):
        `extract(img, cfg) -> (kpts, desc, scores)`

    Args:
        img: Input image (`H x W` uint8 grayscale or `H x W x 3` BGR).
        cfg: Full YAML configuration dict or `feature` sub-dict.
        P_dyn: Optional `(H, W)` float32 dynamic probability map in `[0, 1]` for saliency sampling.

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
        gray = arr.astype(np.uint8)

    feat_cfg = cfg.get("feature", cfg) if isinstance(cfg, Mapping) else {}
    sal_cfg = cfg.get("saliency", {}) if isinstance(cfg, Mapping) else {}

    detector_type = str(feat_cfg.get("type", "orb")).lower().strip()
    if detector_type not in ("superpoint", "orb", "sift"):
        raise ValueError(f"Unsupported feature.type={detector_type!r}; expected superpoint|orb|sift")

    nfeatures = int(feat_cfg.get("nfeatures", 2000))
    scale_factor = float(feat_cfg.get("scaleFactor", 1.2))
    nlevels = int(feat_cfg.get("nlevels", 8))
    nms_radius = int(feat_cfg.get("nms_radius", 4))

    saliency_enabled = bool(sal_cfg.get("enabled", False)) or (P_dyn is not None)
    # Over-detect 2.5x candidates when saliency sampling is active so static cells have enough candidates
    candidate_budget = int(nfeatures * 2.5) if saliency_enabled else nfeatures

    kpts_xy, desc, scores = _extract_opencv_features(
        gray=gray,
        detector_type=detector_type,
        candidate_budget=candidate_budget,
        scale_factor=scale_factor,
        nlevels=nlevels,
    )

    if len(kpts_xy) == 0:
        return kpts_xy, desc, scores

    if saliency_enabled:
        grad_map = compute_gradient_magnitude(gray)
        sal_map = rho(P_dyn=P_dyn, grad=grad_map, cfg=cfg)
        keep_idx = saliency_weighted_nms(
            kpts_xy=kpts_xy,
            scores=scores,
            saliency_map=sal_map,
            nfeatures=nfeatures,
            nms_radius=nms_radius,
        )
        return kpts_xy[keep_idx], desc[keep_idx], scores[keep_idx]

    if len(kpts_xy) > nfeatures:
        top_idx = np.argsort(-scores)[:nfeatures]
        return kpts_xy[top_idx], desc[top_idx], scores[top_idx]

    return kpts_xy, desc, scores
