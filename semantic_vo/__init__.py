"""Instance-aware semantic VO fusion: selective hard filtering, soft-weighting, and 6-DoF ICP motion compensation."""

from semantic_vo.hard_filter import apply as apply_hard_filter
from semantic_vo.hard_filter import compute_keep_mask
from semantic_vo.motion_compensation import estimate as estimate_object_motion
from semantic_vo.soft_weighting import weights as compute_soft_weights

__all__ = [
    "apply_hard_filter",
    "compute_keep_mask",
    "compute_soft_weights",
    "estimate_object_motion",
]
