"""Object-size semantic depth prior regularization (`FR-18`).

Implements Direction #5 (`docs/PROJECT_DEFINITION.md §4.3-5`, `§5.1 FR-18`, `§5.3 IR-4`):
    `depth_prior.regularize(depths, bboxes, cfg) -> depths_reg`

For detected semantic objects of known physical width `W_obj` (e.g., `car ≈ 1.8 m`,
`truck ≈ 2.5 m`, `bus ≈ 2.6 m`, `person ≈ 0.6 m`), estimates a pinhole depth prior:
    `D_sem = f * W_obj / w_bbox`
and solves the quadratic regularizer `min_z (z - z_stereo)^2 + lambda * (z - D_sem)^2`:
    `z_reg = (z_stereo + lambda * D_sem) / (1 + lambda)`
to reduce stereo scale drift under occlusion or low-disparity far-field noise.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.ndimage import find_objects

from semantic.segmentation import CITYSCAPES_CLASSES, CITYSCAPES_NAME_TO_ID
from stereo_vo.dataset import StereoCalibration

# Default physical object widths [m] matching configs/motion_comp.yaml (NFR-4: overridden by YAML)
DEFAULT_OBJECT_WIDTHS: dict[str, float] = {
    "car": 1.8,
    "truck": 2.5,
    "bus": 2.6,
    "person": 0.6,
}


def _depth_prior_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the `depth_prior` sub-dict from a full YAML config or direct sub-dict."""
    if "depth_prior" in cfg and isinstance(cfg["depth_prior"], Mapping):
        return cfg["depth_prior"]
    return cfg


def _get_object_widths(cfg: Mapping[str, Any]) -> dict[str, float]:
    """Resolve class-name -> physical width [m] mapping from YAML config."""
    dp = _depth_prior_cfg(cfg)
    raw = dp.get("object_widths", DEFAULT_OBJECT_WIDTHS)
    widths: dict[str, float] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            widths[str(k).lower().strip()] = float(v)
    for k, v in DEFAULT_OBJECT_WIDTHS.items():
        widths.setdefault(k, v)
    return widths


def extract_bboxes_from_instances(
    labels: np.ndarray,
    instance_ids: np.ndarray,
    cfg: Mapping[str, Any],
    min_pixels: int = 25,
) -> list[dict[str, Any]]:
    """Extract semantic object bounding boxes from `(H, W)` Cityscapes label & instance maps.

    Args:
        labels: `(H, W)` uint8 Cityscapes trainId map (`255` = unlabeled).
        instance_ids: `(H, W)` int32 instance ID map (`0` = background, `1..K` = objects).
        cfg: Full YAML config or `depth_prior` sub-dict containing `object_widths`.
        min_pixels: Minimum pixel area required for a valid object bounding box (`default = 25`).

    Returns:
        List of bounding box dicts with keys `x1, y1, x2, y2, width_px, height_px, class_name,
        class_id, instance_id, area`.
    """
    lbl = np.asarray(labels)
    inst = np.asarray(instance_ids)
    if lbl.shape != inst.shape or lbl.ndim != 2:
        return []

    widths = _get_object_widths(cfg)
    valid_class_ids = {
        CITYSCAPES_NAME_TO_ID[name]: name
        for name in widths
        if name in CITYSCAPES_NAME_TO_ID
    }
    if not valid_class_ids:
        return []

    if lbl.dtype == np.uint8:
        valid_lut = np.zeros(256, dtype=bool)
        for cid in valid_class_ids:
            if 0 <= cid < 256:
                valid_lut[cid] = True
        is_valid_px = valid_lut[lbl]
    else:
        is_valid_px = np.isin(lbl, list(valid_class_ids.keys()))

    inst_valid = np.where(is_valid_px & (inst > 0), inst, 0)
    if inst_valid.size == 0 or int(inst_valid.max()) <= 0:
        return []

    bboxes: list[dict[str, Any]] = []
    slices = find_objects(inst_valid)
    for uid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_inst = inst_valid[sl]
        mask = sub_inst == uid
        area = int(np.count_nonzero(mask))
        if area < min_pixels:
            continue
        sub_lbl = lbl[sl][mask]
        if sub_lbl.dtype == np.uint8 or (np.issubdtype(sub_lbl.dtype, np.integer) and int(sub_lbl.min()) >= 0):
            cid = int(np.bincount(sub_lbl).argmax())
        else:
            cls_vals, cls_counts = np.unique(sub_lbl, return_counts=True)
            cid = int(cls_vals[int(np.argmax(cls_counts))])
        if cid not in valid_class_ids:
            continue

        y1, y2 = float(sl[0].start), float(sl[0].stop - 1)
        x1, x2 = float(sl[1].start), float(sl[1].stop - 1)
        w_px = max(x2 - x1, 1.0)
        h_px = max(y2 - y1, 1.0)
        bboxes.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width_px": w_px,
                "height_px": h_px,
                "class_name": valid_class_ids[cid],
                "class_id": cid,
                "instance_id": int(uid),
                "area": area,
            }
        )
    return bboxes


def _bbox_semantic_depth(
    bbox: Mapping[str, Any],
    focal_length: float,
    widths: Mapping[str, float],
    min_depth: float = 0.5,
    max_depth: float = 80.0,
) -> Optional[float]:
    """Compute `D_sem = f * W_obj / w_bbox` for a single bounding box dict."""
    cls_name = str(bbox.get("class_name", bbox.get("class", ""))).lower().strip()
    if not cls_name and "class_id" in bbox:
        cid = int(bbox["class_id"])
        if 0 <= cid < len(CITYSCAPES_CLASSES):
            cls_name = CITYSCAPES_CLASSES[cid]
    if cls_name not in widths:
        return None

    if "width_px" in bbox:
        w_px = float(bbox["width_px"])
    elif "x1" in bbox and "x2" in bbox:
        w_px = float(bbox["x2"]) - float(bbox["x1"])
    elif "w" in bbox:
        w_px = float(bbox["w"])
    else:
        return None

    if w_px <= 1.0 or focal_length <= 0.0:
        return None

    d_sem = (float(focal_length) * float(widths[cls_name])) / w_px
    if not np.isfinite(d_sem) or d_sem < min_depth or d_sem > max_depth:
        return None
    return float(d_sem)


def compute_semantic_depths(
    pts2d: np.ndarray,
    bboxes: Sequence[Mapping[str, Any]],
    focal_length: float,
    cfg: Mapping[str, Any],
    fallback_depths: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-keypoint semantic depth prior `D_sem` from object bounding boxes (`FR-18`).

    Args:
        pts2d: `(N, 2)` float64 `(u, v)` pixel coordinates.
        bboxes: Sequence of bounding box dicts (`x1, y1, x2, y2, class_name`).
        focal_length: Horizontal camera focal length `f` in pixels.
        cfg: Full YAML config or `depth_prior` sub-dict.
        fallback_depths: Optional `(N,)` stereo depths used where no bbox prior applies
            (if `None`, unassigned entries are filled with `np.nan`).

    Returns:
        Tuple `(d_sem, has_prior)` where `d_sem` is `(N,)` float64 and `has_prior` is `(N,)` bool.
    """
    pts = np.asarray(pts2d, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if fallback_depths is not None and len(fallback_depths) == n:
        d_sem = np.asarray(fallback_depths, dtype=np.float64).copy()
    else:
        d_sem = np.full(n, np.nan, dtype=np.float64)
    has_prior = np.zeros(n, dtype=bool)
    if n == 0 or not bboxes:
        return d_sem, has_prior

    widths = _get_object_widths(cfg)
    tri_cfg = cfg.get("triangulation", {}) if isinstance(cfg, Mapping) else {}
    min_d = float(tri_cfg.get("min_depth", 0.5))
    max_d = float(tri_cfg.get("max_depth", 80.0))

    # Sort largest-area first so smaller (closer / more specific) bboxes overwrite on overlap
    sorted_boxes = sorted(
        bboxes,
        key=lambda b: float(b.get("area", (float(b.get("x2", 0.0)) - float(b.get("x1", 0.0))) ** 2)),
        reverse=True,
    )
    u = pts[:, 0]
    v = pts[:, 1]
    for box in sorted_boxes:
        d_val = _bbox_semantic_depth(box, focal_length, widths, min_depth=min_d, max_depth=max_d)
        if d_val is None:
            continue
        x1, y1 = float(box.get("x1", 0.0)), float(box.get("y1", 0.0))
        x2, y2 = float(box.get("x2", 0.0)), float(box.get("y2", 0.0))
        inside = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
        if np.any(inside):
            d_sem[inside] = d_val
            has_prior[inside] = True

    return d_sem, has_prior


def regularize(
    depths: np.ndarray,
    bboxes: Sequence[Optional[Mapping[str, Any]]],
    cfg: Mapping[str, Any],
    pts2d: Optional[np.ndarray] = None,
    focal_length: float = 718.856,
) -> np.ndarray:
    """Regularize triangulated stereo depths with object-size priors (`FR-18, IR-4`).

    Contract (`PROJECT_DEFINITION.md §5.3 IR-4`):
        `depth_prior.regularize(depths, bboxes, cfg) -> depths_reg`

    Minimizes `(z - z_stereo)^2 + lambda * (z - D_sem)^2` per point:
        `z_reg = (z_stereo + lambda * D_sem) / (1.0 + lambda)`

    Args:
        depths: `(N,)` float64 stereo triangulated depths `Z` in meters.
        bboxes: Either a sequence of `N` per-point bbox dicts (with `None` for background points)
            when `pts2d` is `None`, OR a list of scene-level bbox dicts when `pts2d` `(N, 2)` is
            provided.
        cfg: Full YAML config or `depth_prior` sub-dict (`enabled`, `lambda`, `object_widths`).
        pts2d: Optional `(N, 2)` `(u, v)` keypoint coordinates for matching against scene bboxes.
        focal_length: Camera focal length `f` in pixels (`default = 718.856`, KITTI standard).

    Returns:
        `(N,)` float64 regularized depths in meters. Returns an unchanged copy when
        `depth_prior.enabled` is `False` or `lambda <= 0` (`NFR-3`).
    """
    z = np.asarray(depths, dtype=np.float64).reshape(-1)
    n = len(z)
    if n == 0:
        return z.copy()

    dp = _depth_prior_cfg(cfg)
    if not bool(dp.get("enabled", False)):
        return z.copy()

    lam = float(dp.get("lambda", 0.0))
    if lam <= 0.0 or not bboxes:
        return z.copy()

    tri_cfg = cfg.get("triangulation", {}) if isinstance(cfg, Mapping) else {}
    min_d = float(tri_cfg.get("min_depth", 0.5))
    max_d = float(tri_cfg.get("max_depth", 80.0))
    f_px = float(dp.get("focal_length", focal_length))

    if pts2d is not None:
        valid_boxes = [b for b in bboxes if b is not None]
        d_sem, has_prior = compute_semantic_depths(pts2d, valid_boxes, f_px, cfg, fallback_depths=z)
    else:
        widths = _get_object_widths(cfg)
        d_sem = z.copy()
        has_prior = np.zeros(n, dtype=bool)
        if len(bboxes) == n:
            for i, box in enumerate(bboxes):
                if box is None:
                    continue
                d_val = _bbox_semantic_depth(box, f_px, widths, min_depth=min_d, max_depth=max_d)
                if d_val is not None:
                    d_sem[i] = d_val
                    has_prior[i] = True

    z_reg = z.copy()
    if np.any(has_prior):
        z_reg[has_prior] = (z[has_prior] + lam * d_sem[has_prior]) / (1.0 + lam)
    return np.clip(z_reg, min_d, max_d)


def regularize_for_triangulation(
    depths: np.ndarray,
    pts_l: np.ndarray,
    bboxes: Sequence[Mapping[str, Any]],
    calib: StereoCalibration,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Adapter matching `stereo_vo/triangulation.py::triangulate_stereo(..., depth_prior_fn=...)`.

    Args:
        depths: `(N,)` stereo depths in meters.
        pts_l: `(N, 2)` left-image pixel coordinates.
        bboxes: Scene-level list of semantic bounding box dicts.
        calib: `StereoCalibration` providing exact camera focal length `calib.f`.
        cfg: Full YAML configuration dict.

    Returns:
        `(N,)` float64 regularized depths in meters.
    """
    return regularize(depths=depths, bboxes=bboxes, cfg=cfg, pts2d=pts_l, focal_length=float(calib.f))
