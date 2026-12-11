"""Instance-aware semantic VO fusion: selective hard filtering, soft-weighting, 6-DoF ICP motion compensation, and object-size depth priors."""

from semantic_vo.depth_prior import regularize as regularize_depth_prior
from semantic_vo.hard_filter import apply as apply_hard_filter
from semantic_vo.hard_filter import compute_keep_mask
from semantic_vo.motion_compensation import estimate as estimate_object_motion
from semantic_vo.soft_weighting import weights as compute_soft_weights

__all__ = [
    "apply_hard_filter",
    "compute_keep_mask",
    "compute_soft_weights",
    "estimate_object_motion",
    "regularize_depth_prior",
]
