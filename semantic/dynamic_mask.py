"""Dynamic mask, confidence map, and dynamic probability map construction.

Provides `build_mask(seg, conf, cfg) -> (M, C, P_dyn)`:
    - `M(x, y) = 1` iff the pixel label belongs to the dynamic set `D` (after optional dilation `r`)
    - `C(x, y) = c(x, y)` on dynamic pixels, else 0
    - `P_dyn(x, y)` in `[0, 1]`: dynamic probability consumed by the saliency sampler,
      stereo matching gate, and temporal velocity gate.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

from semantic.segmentation import (
    CITYSCAPES_NAME_TO_ID,
    DEFAULT_DYNAMIC_CLASSES,
    SegmentationResult,
    get_semantic_cfg,
    mask_for_class_ids,
)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def dynamic_class_ids(cfg: Mapping[str, Any]) -> list[int]:
    """Resolve the dynamic class set `D` (names in `semantic.classes`) to Cityscapes trainIds.

    Args:
        cfg: Full YAML config or `semantic` sub-dict.

    Returns:
        Sorted list of Cityscapes trainIds for the configured dynamic classes.
    """
    sem = get_semantic_cfg(cfg)
    names = [str(c).lower().strip() for c in sem.get("classes", DEFAULT_DYNAMIC_CLASSES)]
    return sorted({CITYSCAPES_NAME_TO_ID[n] for n in names if n in CITYSCAPES_NAME_TO_ID})


def dilate_mask(arr: np.ndarray, radius: int) -> np.ndarray:
    """Grey-scale or binary dilation with an elliptical `(2r+1) x (2r+1)` kernel (max filter)."""
    if radius <= 0:
        return arr
    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(arr, kernel, iterations=1)
    out = arr.copy()  # pragma: no cover - numpy fallback (square kernel)
    h, w = arr.shape
    padded = np.pad(arr, radius, mode="constant")
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out = np.maximum(out, padded[dy : dy + h, dx : dx + w])
    return out


def erode_instance_map(instance_ids: np.ndarray, radius: int) -> np.ndarray:
    """Erode all instance masks simultaneously in `O(1)`, zeroing boundary and inter-instance rims.

    A pixel `(y, x)` belongs to the eroded interior core of instance `k > 0` iff every pixel in its
    `(2r+1) x (2r+1)` elliptical neighborhood has label `k` (`min == max == k`), removing both
    mask-to-background boundary bleed and touching-instance seams in a single pass.

    Args:
        instance_ids: `(H, W)` integer instance ID map (`0` = background, `1..K` = instances).
        radius: Erosion radius `r` in pixels (`<= 0` returns a copy unchanged).

    Returns:
        `(H, W)` `int32` eroded core instance ID map.
    """
    inst = np.asarray(instance_ids, dtype=np.int32)
    if radius <= 0 or inst.ndim != 2 or not np.any(inst > 0):
        return inst.copy()
    r = int(radius)
    clipped = np.clip(inst, 0, 65535).astype(np.uint16)
    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        imin = cv2.erode(clipped, kernel, iterations=1)
        imax = cv2.dilate(clipped, kernel, iterations=1)
    else:  # pragma: no cover - numpy fallback
        h, w = clipped.shape
        padded = np.pad(clipped, r, mode="edge")
        imin = clipped.copy()
        imax = clipped.copy()
        for dy in range(2 * r + 1):
            for dx in range(2 * r + 1):
                sl = padded[dy : dy + h, dx : dx + w]
                imin = np.minimum(imin, sl)
                imax = np.maximum(imax, sl)
    return np.where((imin == imax) & (clipped > 0), inst, 0).astype(np.int32)


def build_mask(
    seg: np.ndarray,
    conf: np.ndarray,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build dynamic mask `M`, confidence map `C`, and dynamic probability `P_dyn`.

    Args:
        seg: `(H, W)` uint8 Cityscapes trainId label map (`255` = unknown).
        conf: `(H, W)` float confidence map `c(x, y) in [0, 1]`.
        cfg: Full YAML config or `semantic` sub-dict. Uses `classes` (dynamic set `D`) and
            `dilation` (radius `r` in px, default 0).

    Returns:
        Tuple `(M, C, P_dyn)`:
            - `M`: `(H, W)` bool dynamic mask.
            - `C`: `(H, W)` float32 confidence on dynamic pixels (0 elsewhere).
            - `P_dyn`: `(H, W)` float32 dynamic probability in `[0, 1]`.

    Raises:
        ValueError: If `seg` and `conf` shapes differ or are not 2-D.
    """
    labels = np.asarray(seg)
    conf_arr = np.asarray(conf, dtype=np.float32)
    if labels.ndim != 2 or labels.shape != conf_arr.shape:
        raise ValueError(f"seg shape {labels.shape} and conf shape {conf_arr.shape} must be equal 2-D arrays")

    sem = get_semantic_cfg(cfg)
    radius = int(sem.get("dilation", 0) or 0)

    dyn_ids = dynamic_class_ids(cfg)
    M = mask_for_class_ids(labels, dyn_ids)
    C = np.where(M, np.clip(conf_arr, 0.0, 1.0), 0.0).astype(np.float32)

    if radius > 0:
        # Dilate the confidence so boundary pixels inherit the owning instance's confidence
        C = dilate_mask(C, radius).astype(np.float32)
        M = dilate_mask(M.astype(np.uint8), radius).astype(bool)

    P_dyn = C.copy()
    return M, C, P_dyn


def build_mask_from_result(
    result: SegmentationResult,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(M, C, P_dyn)` from a `SegmentationResult`, honoring the skip guard flag.

    When `result.skipped` is True all three maps are zero so downstream modules behave exactly
    like the geometric-only baseline (`semantic_skipped=True`).

    Args:
        result: Output of `SemanticSegmenter.segment`.
        cfg: Full YAML config or `semantic` sub-dict.

    Returns:
        Tuple `(M, C, P_dyn)` as in `build_mask`.
    """
    if result.skipped:
        h, w = result.shape
        return (
            np.zeros((h, w), dtype=bool),
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
        )
    return build_mask(result.labels, result.confidence, cfg)


def mask_ratio(M: np.ndarray) -> float:
    """Return the fraction of dynamic pixels `(#M==1) / (H*W)`."""
    arr = np.asarray(M, dtype=bool)
    return float(arr.mean()) if arr.size else 0.0


def sample_at(
    image_map: np.ndarray,
    pts: np.ndarray,
    fill_value: Optional[Any] = None,
) -> np.ndarray:
    """Sample a per-pixel map at keypoint locations `(u, v)` (nearest pixel).

    Typical use: per-correspondence labels for protected RANSAC (`semantic_labels`), `M` for
    hard filtering, or `C` for soft weighting.

    Args:
        image_map: `(H, W)` map to sample.
        pts: `(N, 2)` pixel coordinates `(u, v)`.
        fill_value: Value for points outside the image (default: clip to the border).

    Returns:
        `(N,)` array of sampled values with the dtype of `image_map`.
    """
    arr = np.asarray(image_map)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.empty((0,), dtype=arr.dtype)
    h, w = arr.shape[:2]
    u = np.round(p[:, 0]).astype(np.int64)
    v = np.round(p[:, 1]).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    vals = arr[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)]
    if fill_value is not None:
        vals = np.where(inside, vals, fill_value).astype(arr.dtype)
    return vals


def summarize_classes(seg: np.ndarray, class_names: Sequence[str] = DEFAULT_DYNAMIC_CLASSES) -> dict[str, float]:
    """Return per-class pixel ratios for diagnostics logging.

    Args:
        seg: `(H, W)` Cityscapes trainId label map.
        class_names: Class names to report.

    Returns:
        Dict `{class_name: pixel_ratio}`.
    """
    labels = np.asarray(seg)
    total = float(labels.size) if labels.size else 1.0
    return {
        name: float(np.count_nonzero(labels == CITYSCAPES_NAME_TO_ID[name])) / total
        for name in class_names
        if name in CITYSCAPES_NAME_TO_ID
    }
