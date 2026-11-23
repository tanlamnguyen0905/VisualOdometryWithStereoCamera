"""Semantic module: real-time segmentation, offline mask cache, and dynamic masks (FR-10..FR-13).

Public symbols are resolved lazily (PEP 562) so that:
    - `import semantic` stays cheap (NFR-3 import smoke test; `ultralytics`/`torch` load only on first inference),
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
    "segment": "semantic.segmentation",
    "build_mask": "semantic.dynamic_mask",
    "build_mask_from_result": "semantic.dynamic_mask",
    "dynamic_class_ids": "semantic.dynamic_mask",
    "mask_ratio": "semantic.dynamic_mask",
    "sample_at": "semantic.dynamic_mask",
    "summarize_classes": "semantic.dynamic_mask",
    "build_motion_masks": "semantic.temporal_filter",
    "compute_reprojection_residuals": "semantic.temporal_filter",
    "filter_dynamic": "semantic.temporal_filter",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily import and return a public symbol from its submodule."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'semantic' has no attribute {name!r}")
    return getattr(importlib.import_module(module_name), name)
