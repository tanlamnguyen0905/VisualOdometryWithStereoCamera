"""Unit tests for YAML configurations and schema validation (FR-28, FR-29)."""

from __future__ import annotations

from pathlib import Path

import pytest

from main import load_config, validate_config_schema

CORE_CONFIGS = [
    "configs/baseline.yaml",
    "configs/mask_only.yaml",
    "configs/hard_temporal.yaml",
    "configs/soft_weight.yaml",
    "configs/motion_comp.yaml",
]


@pytest.mark.parametrize("cfg_rel_path", CORE_CONFIGS)
def test_core_configs_exist_and_validate(cfg_rel_path: str) -> None:
    """Verify all 5 core YAML configs exist, parse cleanly, and pass FR-29 schema validation."""
    path = Path(cfg_rel_path)
    assert path.exists(), f"Missing core config: {path}"
    cfg = load_config(path)
    assert not cfg.get("_missing"), f"Config marked missing: {path}"
    assert "_error" not in cfg, f"YAML parse error in {path}: {cfg.get('_error')}"
    assert cfg.get("_schema_errors") == [], f"Schema errors in {path}: {cfg.get('_schema_errors')}"


def test_config_method_progression() -> None:
    """Verify M1 -> M2-mask -> M2 -> M2b -> M3 flags match PROJECT_DEFINITION.md §6.1."""
    m1 = load_config(Path("configs/baseline.yaml"))
    m2_mask = load_config(Path("configs/mask_only.yaml"))
    m2 = load_config(Path("configs/hard_temporal.yaml"))
    m2b = load_config(Path("configs/soft_weight.yaml"))
    m3 = load_config(Path("configs/motion_comp.yaml"))

    # M1: geometric only
    assert m1["semantic"]["enabled"] is False
    assert m1["motion_comp"]["enabled"] is False

    # M2-mask: blind semantic deletion (tau_motion == 0)
    assert m2_mask["semantic"]["enabled"] is True
    assert m2_mask["semantic"]["mode"] == "mask_only"
    assert m2_mask["soft_weight"]["enabled"] is False

    # M2: selective temporal-aware hard filter
    assert m2["semantic"]["enabled"] is True
    assert m2["semantic"]["mode"] == "hard_temporal"
    assert m2["semantic"]["tau_motion"] > 0.0

    # M2b: adaptive soft weighting + saliency
    assert m2b["soft_weight"]["enabled"] is True
    assert m2b["saliency"]["enabled"] is True
    assert m2b["motion_comp"]["enabled"] is False

    # M3: full hybrid BA (soft weighting + ICP motion comp + saliency + depth prior)
    assert m3["soft_weight"]["enabled"] is True
    assert m3["motion_comp"]["enabled"] is True
    assert m3["depth_prior"]["enabled"] is True
    assert m3["depth_prior"]["lambda"] > 0.0


def test_validate_config_schema_catches_missing_keys() -> None:
    """Verify validate_config_schema reports missing sections and invalid enum values."""
    bad_cfg = {"feature": {"type": "invalid_detector"}}
    errs = validate_config_schema(bad_cfg)
    assert any("feature.type" in e for e in errs)
    assert any("Missing or non-dict section 'semantic'" in e for e in errs)

