"""Instance-aware semantic perception package (YOLOv8s-Seg, dynamic masks, and 3-frame filtering).

Note on naming:
    Following Robotics/SLAM convention, `semantic/` represents the perception branch (as opposed to
    pure geometry in `stereo_vo/`). Internally it runs **instance segmentation** (`YOLOv8s-Seg`) to
    produce both per-pixel class `labels` (semantic level) and per-object `instance_ids` (instance
    level, required for per-instance 3-frame voting, 6-DoF ICP motion compensation, and bbox depth priors).

Public symbols are resolved lazily (PEP 562) so that:
    - `import semantic` stays cheap (`ultralytics`/`torch` load only on first inference),
    - `python -m semantic.segmentation` runs without the runpy double-import warning.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "CITYSCAPES_CLASSES": "semantic.segmentation",
    "CITYSCAPES_NAME_TO_ID": "semantic.segmentation",
    "IGNORE_LABEL": "semantic.segmentation",
    "SegmentationResult": "semantic.segmentation",
    "SemanticSegmenter": "semantic.segmentation",
    "empty_result": "semantic.segmentation",
    "get_semantic_cfg": "semantic.segmentation",
    "mask_for_class_ids": "semantic.segmentation",
    "segment": "semantic.segmentation",
    "build_mask": "semantic.dynamic_mask",
    "build_mask_from_result": "semantic.dynamic_mask",
    "dilate_mask": "semantic.dynamic_mask",
    "dynamic_class_ids": "semantic.dynamic_mask",
    "erode_instance_map": "semantic.dynamic_mask",
    "mask_ratio": "semantic.dynamic_mask",
    "sample_at": "semantic.dynamic_mask",
    "summarize_classes": "semantic.dynamic_mask",
    "DynamicFilterOutput": "semantic.temporal_filter",
    "build_motion_masks": "semantic.temporal_filter",
    "compute_chi2_scores": "semantic.temporal_filter",
    "compute_directional_coherence": "semantic.temporal_filter",
    "compute_gated_relative_residuals": "semantic.temporal_filter",
    "compute_mad_scores": "semantic.temporal_filter",
    "compute_relative_residuals": "semantic.temporal_filter",
    "compute_reprojection_residual_vectors": "semantic.temporal_filter",
    "compute_reprojection_residuals": "semantic.temporal_filter",
    "compute_stereo_ray_sensitivity": "semantic.temporal_filter",
    "filter_dynamic": "semantic.temporal_filter",
    "filter_dynamic_stateful": "semantic.temporal_filter",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily import and return a public symbol from its submodule."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'semantic' has no attribute {name!r}")
    return getattr(importlib.import_module(module_name), name)
