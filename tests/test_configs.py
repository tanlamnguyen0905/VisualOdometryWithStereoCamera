"""Unit tests for YAML method configurations and schema validation."""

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
    """Verify all 5 core YAML configs exist, parse cleanly, and pass schema validation."""
    path = Path(cfg_rel_path)
    assert path.exists(), f"Missing core config: {path}"
    cfg = load_config(path)
    assert not cfg.get("_missing"), f"Config marked missing: {path}"
    assert "_error" not in cfg, f"YAML parse error in {path}: {cfg.get('_error')}"
    assert cfg.get("_schema_errors") == [], f"Schema errors in {path}: {cfg.get('_schema_errors')}"


def test_config_method_progression() -> None:
    """Verify M1 -> M2-mask -> M2 -> M2b -> M3 flags match docs/PROJECT_DEFINITION.md §4."""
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

    # M3: full hybrid BA (soft weighting + ICP motion comp + saliency)
    assert m3["soft_weight"]["enabled"] is True
    assert m3["motion_comp"]["enabled"] is True
    assert m3["saliency"]["enabled"] is True


def test_validate_config_schema_catches_missing_keys() -> None:
    """Verify validate_config_schema reports missing sections and invalid enum values."""
    bad_cfg = {"feature": {"type": "invalid_detector"}}
    errs = validate_config_schema(bad_cfg)
    assert any("feature.type" in e for e in errs)
    assert any("Missing or non-dict section 'semantic'" in e for e in errs)


def test_validate_optional_relative_motion_keys() -> None:
    """Verify optional relative-motion keys validate cleanly when valid and report errors when invalid."""
    cfg = load_config(Path("configs/hard_temporal.yaml"))
    cfg["semantic"]["relative_motion"] = True
    cfg["semantic"]["tau_delta"] = 2.0
    cfg["semantic"]["e_base_cap"] = 2.0
    cfg["semantic"]["min_static_anchors"] = 10
    assert validate_config_schema(cfg) == []

    cfg["semantic"]["relative_motion"] = "yes"
    cfg["semantic"]["tau_delta"] = -0.5
    cfg["semantic"]["min_static_anchors"] = 0
    errs = validate_config_schema(cfg)
    assert any("semantic.relative_motion" in e for e in errs)
    assert any("semantic.tau_delta" in e for e in errs)
    assert any("semantic.min_static_anchors" in e for e in errs)


def test_unified_package1_package2_flags_locked_in_core_configs() -> None:
    """Verify M2, M2b, and M3 YAML configs ship with Unified Chi^2_2 Package 1+2 enabled by default."""
    for rel_p in ("configs/hard_temporal.yaml", "configs/soft_weight.yaml", "configs/motion_comp.yaml"):
        cfg = load_config(Path(rel_p))
        sem = cfg["semantic"]
        assert sem["relative_motion"] is True
        assert sem["relative_mode"] == "chi2"
        assert sem["chi2_thresh"] == pytest.approx(5.991)
        assert sem["depth_cov_enabled"] is True
        assert sem["vote_erosion"] == 3
        assert sem["moving_dilation"] == 4
        assert sem["coherence_enabled"] is True
        assert sem["log_odds_enabled"] is True

    m3 = load_config(Path("configs/motion_comp.yaml"))
    assert m3["motion_comp"]["decouple_icp_gate"] is True
    assert m3["motion_comp"]["prefer_core_icp"] is True


@pytest.mark.parametrize("cfg_rel_path", CORE_CONFIGS)
def test_core_configs_lock_synchronized_stereo_ba(cfg_rel_path: str) -> None:
    """Verify all 5 canonical configs lock Stereo Hybrid BA and identical non-semantic settings."""
    cfg = load_config(Path(cfg_rel_path))
    assert cfg["seed"] == 42
    assert cfg["feature"]["type"] == "orb"
    assert cfg["feature"]["nfeatures"] == 2000
    assert cfg["matcher"]["ratio"] == pytest.approx(0.75)
    assert cfg["saliency"]["minmax_norm"] is True
    assert cfg["saliency"]["nms_mode"] == "grid"
    assert cfg["ransac"]["stereo_ba"] is True


def test_canonical_m3_locks_r6_stereo_consistent_flags() -> None:
    """Verify canonical configs/motion_comp.yaml ships with the finalized R6 Stereo-Consistent suite."""
    m3 = load_config(Path("configs/motion_comp.yaml"))
    assert m3["ransac"]["stereo_ba"] is True
    assert m3["ransac"]["stage1_stereo_ba"] is True
    mc = m3["motion_comp"]
    assert mc["refine_init_ba"] is True
    assert mc["stereo_inv_var_icp"] is True
    assert mc["symmetric_stereo_icp"] is True
    assert mc["refine_obj_reproj"] is True
    assert mc["refine_obj_stereo"] is True
    assert mc["quality_weighted_comp"] is True
    assert mc["max_obj_translation_m"] == pytest.approx(3.0)
    assert mc["max_obj_rotation_deg"] == pytest.approx(10.0)
    assert mc["max_obj_tilt_deg"] == pytest.approx(4.0)
    assert mc["comp_reproj_gate_px"] == pytest.approx(2.5)


def test_validate_stereo_ba_schema_errors() -> None:
    """Verify validate_config_schema catches invalid stereo_ba and motion_comp flag types."""
    cfg = load_config(Path("configs/motion_comp.yaml"))
    cfg["ransac"]["stereo_ba"] = "yes"
    cfg["ransac"]["stereo_u_r_weight"] = -1.0
    cfg["motion_comp"]["refine_obj_stereo"] = 123
    errs = validate_config_schema(cfg)
    assert any("ransac.stereo_ba" in e for e in errs)
    assert any("ransac.stereo_u_r_weight" in e for e in errs)
    assert any("motion_comp.refine_obj_stereo" in e for e in errs)


