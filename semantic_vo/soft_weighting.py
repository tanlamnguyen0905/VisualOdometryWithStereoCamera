"""Adaptive semantic soft-weighting for Bundle Adjustment (`M2b`).

Implements FR-16 (docs/PROJECT_DEFINITION.md §4.3-2 & §5.1) and IR-4:
    `soft_weighting.weights(C, labels, is_moving, cfg) -> W`

Instead of binary 0/1 hard deletion, assigns each correspondence a continuous weight
`w_i in [w_min, w_max]` (default `[0.30, 0.95]`) derived from semantic class, 3-frame
temporal motion state (parked vs. moving), and segmentation confidence `c_i in [0, 1]`.
Downstream Hybrid BA (`stereo_vo/pose_estimation.py::refine_hybrid_ba`) scales each
Jacobian / residual row by `sqrt(w_i)` while preserving Huber robust loss (`FR-20, FR-21`).

Weighting modes (`soft_weight.mode` in YAML):
    - `"lut"` (default): Class-and-motion lookup table modulated by `alpha` and confidence `c_i`:
        `w_i = w_static - alpha * c_eff * (w_static - w_lut(class, is_moving))`
      When `alpha = 1.0` and `c_eff = 1.0`, `w_i == w_lut`.
    - `"sigmoid"`: Smooth sigmoid confidence weighting `s_i = sigmoid(k * (c_i - 0.5))` mapped
      onto `[w_min, w_static]` for moving dynamic pixels while keeping static / parked-car
      landmarks near `w_static` / `w_parked`.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

from semantic.dynamic_mask import sample_at
from semantic.segmentation import CITYSCAPES_CLASSES, CITYSCAPES_NAME_TO_ID, IGNORE_LABEL

# Default class LUT matching configs/soft_weight.yaml (NFR-4: always overridden by YAML cfg)
DEFAULT_WEIGHT_TABLE: dict[str, float] = {
    "road": 0.95,
    "building": 0.95,
    "pole": 0.90,
    "parked_car": 0.90,
    "pedestrian": 0.50,
    "moving_car": 0.30,
}

# Cityscapes trainIds grouped by motion/rigidity semantics
_RIGID_VEHICLE_IDS: set[int] = {
    CITYSCAPES_NAME_TO_ID["car"],
    CITYSCAPES_NAME_TO_ID["truck"],
    CITYSCAPES_NAME_TO_ID["bus"],
    CITYSCAPES_NAME_TO_ID["train"],
}
_PEDESTRIAN_IDS: set[int] = {
    CITYSCAPES_NAME_TO_ID["person"],
    CITYSCAPES_NAME_TO_ID["rider"],
}
_TWO_WHEELER_IDS: set[int] = {
    CITYSCAPES_NAME_TO_ID["motorcycle"],
    CITYSCAPES_NAME_TO_ID["bicycle"],
}
_DYNAMIC_ALL_IDS: set[int] = _RIGID_VEHICLE_IDS | _PEDESTRIAN_IDS | _TWO_WHEELER_IDS


def _soft_weight_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the `soft_weight` sub-dictionary from a full YAML config or direct sub-dict."""
    if "soft_weight" in cfg and isinstance(cfg["soft_weight"], Mapping):
        return cfg["soft_weight"]
    return cfg


def _resolve_length(
    C: Optional[np.ndarray],
    labels: Optional[Sequence[int | str] | np.ndarray],
    is_moving: Optional[np.ndarray],
    pts2d: Optional[np.ndarray],
) -> int:
    """Infer correspondence count `N` from the provided 1-D arrays or `(N, 2)` coordinates."""
    if pts2d is not None:
        return int(np.asarray(pts2d).reshape(-1, 2).shape[0])
    for arr in (labels, C, is_moving):
        if arr is not None:
            a = np.asarray(arr)
            if a.ndim == 1:
                return int(a.shape[0])
            if a.ndim == 2:
                return int(a.size)
    return 0


def _to_1d_confidence(
    C: Optional[np.ndarray],
    n: int,
    pts2d: Optional[np.ndarray],
) -> np.ndarray:
    """Convert confidence input (`None`, `(N,)`, or `(H, W)`) into `(N,)` float64 in `[0, 1]`."""
    if C is None:
        return np.ones(n, dtype=np.float64)
    arr = np.asarray(C, dtype=np.float64)
    if arr.ndim == 2:
        if pts2d is not None:
            arr = sample_at(arr, pts2d, fill_value=0.0).astype(np.float64)
        else:
            arr = arr.reshape(-1)
    else:
        arr = arr.reshape(-1)
    if len(arr) != n:
        raise ValueError(f"Confidence array length {len(arr)} does not match correspondence count {n}")
    return np.clip(arr, 0.0, 1.0)


def _to_1d_labels(
    labels: Optional[Sequence[int | str] | np.ndarray],
    n: int,
    pts2d: Optional[np.ndarray],
) -> np.ndarray:
    """Convert semantic label input (`None`, `(N,)` ints/strs, or `(H, W)`) into `(N,)` int32 trainIds."""
    if labels is None:
        return np.full(n, IGNORE_LABEL, dtype=np.int32)
    arr = np.asarray(labels)
    if arr.ndim == 2:
        if pts2d is not None:
            sampled = sample_at(arr, pts2d, fill_value=IGNORE_LABEL)
            return sampled.astype(np.int32).reshape(-1)
        arr = arr.reshape(-1)
    else:
        arr = arr.reshape(-1)

    if len(arr) != n:
        raise ValueError(f"Labels length {len(arr)} does not match correspondence count {n}")

    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int32)

    out = np.full(n, IGNORE_LABEL, dtype=np.int32)
    for i, item in enumerate(arr):
        if isinstance(item, (int, np.integer)):
            out[i] = int(item)
        elif isinstance(item, str):
            name = item.lower().strip()
            if name in CITYSCAPES_NAME_TO_ID:
                out[i] = CITYSCAPES_NAME_TO_ID[name]
    return out


def _to_1d_moving(
    is_moving: Optional[np.ndarray],
    n: int,
    pts2d: Optional[np.ndarray],
) -> np.ndarray:
    """Convert motion state input (`None`, `(N,)`, or `(H, W)`) into `(N,)` bool array."""
    if is_moving is None:
        return np.zeros(n, dtype=bool)
    arr = np.asarray(is_moving, dtype=bool)
    if arr.ndim == 2:
        if pts2d is not None:
            arr = sample_at(arr, pts2d, fill_value=False).astype(bool)
        else:
            arr = arr.reshape(-1)
    else:
        arr = arr.reshape(-1)
    if len(arr) != n:
        raise ValueError(f"is_moving length {len(arr)} does not match correspondence count {n}")
    return arr


def _lookup_class_weight(
    class_id: int,
    moving: bool,
    table: Mapping[str, float],
    w_static_default: float,
) -> tuple[float, bool]:
    """Resolve base LUT weight and whether the class is dynamic.

    Args:
        class_id: Cityscapes trainId (`0..18`) or `IGNORE_LABEL` (`255`).
        moving: True if 3-frame temporal consistency flagged this keypoint as moving.
        table: Class weight lookup table from `soft_weight.table`.
        w_static_default: Default weight for unlabeled / generic static classes.

    Returns:
        Tuple `(w_lut, is_dynamic_class)`.
    """
    if class_id == IGNORE_LABEL or class_id < 0 or class_id >= len(CITYSCAPES_CLASSES):
        if moving:
            return float(table.get("moving_car", 0.30)), True
        return w_static_default, False

    if class_id in _PEDESTRIAN_IDS:
        return float(table.get("pedestrian", 0.50)), True

    if class_id in _RIGID_VEHICLE_IDS:
        if moving:
            return float(table.get("moving_car", 0.30)), True
        return float(table.get("parked_car", 0.90)), True

    if class_id in _TWO_WHEELER_IDS:
        if moving:
            return float(table.get("pedestrian", table.get("moving_car", 0.50))), True
        return float(table.get("parked_car", 0.90)), True

    class_name = CITYSCAPES_CLASSES[class_id]
    if class_name in table:
        return float(table[class_name]), False
    return w_static_default, False


def weights(
    C: Optional[np.ndarray],
    labels: Optional[Sequence[int | str] | np.ndarray],
    is_moving: Optional[np.ndarray],
    cfg: Mapping[str, Any],
    pts2d: Optional[np.ndarray] = None,
    as_matrix: bool = False,
) -> np.ndarray:
    """Compute adaptive soft weights `W` for weighted Bundle Adjustment (`FR-16, IR-4`).

    Contract (`PROJECT_DEFINITION.md §5.3 IR-4`):
        `soft_weighting.weights(C, labels, is_moving, cfg) -> W`

    Args:
        C: Semantic confidence `c_i in [0, 1]` as `(N,)` 1-D array, `(H, W)` 2-D map (requires
            `pts2d`), or `None` (treated as full confidence `1.0`).
        labels: Semantic class labels (Cityscapes trainIds `0..18` / `255` or class names) as
            `(N,)` 1-D array, `(H, W)` 2-D map (requires `pts2d`), or `None`.
        is_moving: 3-frame temporal motion flags from `temporal_filter.filter_dynamic` as `(N,)`
            bool array, `(H, W)` bool mask (requires `pts2d`), or `None` (treated as static).
        cfg: Full YAML configuration dict or `soft_weight` sub-dict. Reads `enabled`, `mode`
            (`"lut"` | `"sigmoid"`), `alpha` (`0..1`), `sigmoid_k`, and `table`.
        pts2d: Optional `(N, 2)` `(u, v)` keypoint coordinates used to sample 2-D `(H, W)` inputs.
        as_matrix: If `True`, return `(N, N)` diagonal matrix `diag(w)`; otherwise return `(N,)`
            1-D float64 vector (accepted directly by `pose_estimation.estimate`, `default = False`).

    Returns:
        `(N,)` float64 weight vector (or `(N, N)` diagonal matrix if `as_matrix=True`) with entries
        bounded in `[w_min, w_max]` (default `[0.30, 0.95]`). When `soft_weight.enabled` is `False`,
        returns uniform ones (`NFR-3`).
    """
    n = _resolve_length(C, labels, is_moving, pts2d)
    if n == 0:
        empty = np.empty((0,), dtype=np.float64)
        return np.diag(empty) if as_matrix else empty

    sw_cfg = _soft_weight_cfg(cfg)
    if not bool(sw_cfg.get("enabled", True)):
        ones = np.ones(n, dtype=np.float64)
        return np.diag(ones) if as_matrix else ones

    mode = str(sw_cfg.get("mode", "lut")).lower().strip()
    alpha = float(np.clip(sw_cfg.get("alpha", 0.8), 0.0, 1.0))
    sigmoid_k = float(sw_cfg.get("sigmoid_k", 6.0))

    raw_table = sw_cfg.get("table", DEFAULT_WEIGHT_TABLE)
    table: dict[str, float] = {
        str(k).lower().strip(): float(v)
        for k, v in (raw_table.items() if isinstance(raw_table, Mapping) else DEFAULT_WEIGHT_TABLE.items())
    }
    for k, v in DEFAULT_WEIGHT_TABLE.items():
        table.setdefault(k, v)

    w_min = float(sw_cfg.get("w_min", min(table.values())))
    w_max = float(sw_cfg.get("w_max", max(table.values())))
    w_static_default = float(table.get("static", max(table.get("road", 0.95), table.get("building", 0.95))))

    conf_1d = _to_1d_confidence(C, n, pts2d)
    lbl_1d = _to_1d_labels(labels, n, pts2d)
    mov_1d = _to_1d_moving(is_moving, n, pts2d)

    w_out = np.full(n, w_static_default, dtype=np.float64)

    if mode == "sigmoid":
        # Sigmoid confidence weighting: w_i = w_static - alpha * sigmoid(k * (c_i - 0.5)) * (w_static - w_target)
        w_parked = float(table.get("parked_car", 0.90))
        w_ped = float(table.get("pedestrian", 0.50))
        w_mov = float(table.get("moving_car", 0.30))

        for i in range(n):
            cid = int(lbl_1d[i])
            mov = bool(mov_1d[i])
            c_i = float(conf_1d[i])
            is_dyn = (cid in _DYNAMIC_ALL_IDS) or mov

            if not is_dyn:
                w_lut, _ = _lookup_class_weight(cid, False, table, w_static_default)
                w_out[i] = w_lut
                continue

            sig = 1.0 / (1.0 + float(np.exp(-sigmoid_k * (c_i - 0.5))))
            if cid in _PEDESTRIAN_IDS:
                target = w_ped
            elif mov:
                target = w_mov
            else:
                target = w_parked
            w_out[i] = w_static_default - alpha * sig * (w_static_default - target)
    else:
        # Default "lut" mode: class-and-motion LUT modulated by alpha and semantic confidence
        for i in range(n):
            cid = int(lbl_1d[i])
            mov = bool(mov_1d[i])
            w_lut, is_dyn = _lookup_class_weight(cid, mov, table, w_static_default)

            if not is_dyn:
                w_out[i] = w_lut
            else:
                # If confidence map has 0 on a labeled/moving dynamic point (e.g. dilated border),
                # fall back to 1.0 so moving objects are still properly down-weighted.
                c_eff = float(conf_1d[i]) if conf_1d[i] > 0.0 else 1.0
                w_out[i] = w_static_default - alpha * c_eff * (w_static_default - w_lut)

    w_out = np.clip(w_out, w_min, w_max)
    return np.diag(w_out) if as_matrix else w_out
