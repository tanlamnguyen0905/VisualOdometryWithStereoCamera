"""Unit tests for the semantic module (FR-10..FR-13, IR-4 `build_mask`)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from semantic.dynamic_mask import (
    build_mask,
    build_mask_from_result,
    dynamic_class_ids,
    mask_ratio,
    sample_at,
)
from semantic.segmentation import (
    CITYSCAPES_NAME_TO_ID,
    IGNORE_LABEL,
    SemanticSegmenter,
    empty_result,
)

H, W = 60, 120
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}


def _square(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


class FakeYOLO:
    """Minimal stand-in for an Ultralytics YOLO model (names + predict)."""

    def __init__(self, detections: list[tuple[int, float, np.ndarray]]):
        self.names = COCO_NAMES
        self.detections = detections
        self.calls: list[dict] = []

    def predict(self, source, **kwargs):
        self.calls.append({"shape": np.asarray(source).shape, **kwargs})
        if not self.detections:
            return [SimpleNamespace(boxes=SimpleNamespace(cls=np.empty(0), conf=np.empty(0)), masks=None)]
        cls = np.array([d[0] for d in self.detections], dtype=np.float32)
        conf = np.array([d[1] for d in self.detections], dtype=np.float32)
        polys = [d[2] for d in self.detections]
        return [SimpleNamespace(boxes=SimpleNamespace(cls=cls, conf=conf), masks=SimpleNamespace(xy=polys))]


class ExplodingModel(FakeYOLO):
    """Model that must never be called (used to prove cache hits bypass inference)."""

    def predict(self, source, **kwargs):  # pragma: no cover - failure path
        raise AssertionError("inference should have been bypassed by the offline cache")


def _cfg(**overrides) -> dict:
    sem = {
        "model": "YOLOv8_Cityscapes.pt",
        "classes": ["person", "car", "truck", "bus", "motorcycle", "bicycle"],
        "threshold": 0.5,
        "dilation": 0,
        "tau_conf": 0.3,
    }
    sem.update(overrides)
    return {"semantic": sem}


CITYSCAPES_NAMES_DICT = {
    0: "road", 1: "sidewalk", 2: "building", 3: "wall", 4: "fence", 5: "pole",
    6: "traffic light", 7: "traffic sign", 8: "vegetation", 9: "terrain", 10: "sky",
    11: "person", 12: "rider", 13: "car", 14: "truck", 15: "bus", 16: "train",
    17: "motorcycle", 18: "bicycle",
}


class FakeCityscapesYOLO:
    """Stand-in for a Cityscapes-trained model that produces road, building, and car."""

    def __init__(self, detections: list[tuple[int, float, np.ndarray]]):
        self.names = CITYSCAPES_NAMES_DICT
        self.detections = detections
        self.calls: list[dict] = []

    def predict(self, source, **kwargs):
        self.calls.append({"shape": np.asarray(source).shape, **kwargs})
        if not self.detections:
            return [SimpleNamespace(boxes=SimpleNamespace(cls=np.empty(0), conf=np.empty(0)), masks=None)]
        cls = np.array([d[0] for d in self.detections], dtype=np.float32)
        conf = np.array([d[1] for d in self.detections], dtype=np.float32)
        polys = [d[2] for d in self.detections]
        return [SimpleNamespace(boxes=SimpleNamespace(cls=cls, conf=conf), masks=SimpleNamespace(xy=polys))]


def test_segment_cityscapes_native_model():
    # 0 = road, 2 = building, 13 = car in Cityscapes
    model = FakeCityscapesYOLO([
        (0, 0.95, _square(0, 30, 120, 60)),     # road on lower half
        (2, 0.90, _square(0, 0, 40, 30)),       # building on upper left
        (13, 0.85, _square(50, 20, 80, 50)),    # car in the middle
    ])
    seg = SemanticSegmenter(_cfg(model="YOLOv8_Cityscapes.pt"), model=model, device="cpu")
    assert seg.is_cityscapes
    res = seg.segment(np.zeros((H, W), dtype=np.uint8))

    assert res.labels[45, 10] == CITYSCAPES_NAME_TO_ID["road"]
    assert res.labels[10, 10] == CITYSCAPES_NAME_TO_ID["building"]
    assert res.labels[30, 60] == CITYSCAPES_NAME_TO_ID["car"]

    M, C, P = build_mask_from_result(res, _cfg())
    # Road and building must NOT be dynamic
    assert not M[45, 10] and not M[10, 10]
    # Car MUST be dynamic
    assert M[30, 60]
    assert C[30, 60] == pytest.approx(0.85)


# ---------------------------------------------------------------- segmentation (FR-10)
def test_segment_maps_coco_to_cityscapes_and_shapes():
    model = FakeYOLO([(2, 0.9, _square(10, 10, 30, 30)), (0, 0.8, _square(60, 20, 70, 50))])
    seg = SemanticSegmenter(_cfg(), model=model, device="cpu")
    res = seg.segment(np.zeros((H, W), dtype=np.uint8))

    assert res.labels.shape == (H, W) and res.labels.dtype == np.uint8
    assert res.confidence.shape == (H, W) and res.confidence.dtype == np.float32
    assert res.labels[20, 20] == CITYSCAPES_NAME_TO_ID["car"]
    assert res.labels[30, 65] == CITYSCAPES_NAME_TO_ID["person"]
    assert res.labels[5, 100] == IGNORE_LABEL
    assert res.confidence[20, 20] == pytest.approx(0.9)
    assert res.confidence[5, 100] == 0.0
    assert res.num_instances == 2
    assert res.instance_ids[20, 20] != res.instance_ids[30, 65]
    assert not res.skipped and res.source == "online"


def test_segment_requests_only_dynamic_classes_and_converts_grayscale():
    model = FakeYOLO([])
    seg = SemanticSegmenter(_cfg(), model=model, device="cpu")
    seg.segment(np.zeros((H, W), dtype=np.uint8))
    call = model.calls[-1]
    assert call["shape"] == (H, W, 3)  # grayscale KITTI image_0 expanded to 3 channels
    assert sorted(call["classes"]) == [0, 1, 2, 3, 5, 7]  # 'traffic light' (9) excluded
    assert call["conf"] == pytest.approx(0.5)


def test_overlapping_instances_keep_most_confident_label():
    model = FakeYOLO([(2, 0.95, _square(10, 10, 40, 40)), (0, 0.6, _square(20, 20, 50, 50))])
    res = SemanticSegmenter(_cfg(), model=model, device="cpu").segment(np.zeros((H, W, 3), dtype=np.uint8))
    assert res.labels[30, 30] == CITYSCAPES_NAME_TO_ID["car"]  # overlap owned by conf 0.95
    assert res.labels[45, 45] == CITYSCAPES_NAME_TO_ID["person"]


def test_unknown_class_raises():
    with pytest.raises(ValueError):
        SemanticSegmenter(_cfg(classes=["road"]), model=FakeYOLO([]), device="cpu")


# ---------------------------------------------------------------- skip guard (FR-13)
def test_low_confidence_frame_is_skipped_and_mask_zeroed():
    model = FakeYOLO([(2, 0.55, _square(10, 10, 30, 30))])
    seg = SemanticSegmenter(_cfg(tau_conf=0.7), model=model, device="cpu")
    res = seg.segment(np.zeros((H, W), dtype=np.uint8))
    assert res.skipped and res.skip_reason == "low_confidence"
    M, C, P = build_mask_from_result(res, _cfg())
    assert not M.any() and not C.any() and not P.any()


def test_latency_budget_guard_only_when_enforced():
    model = FakeYOLO([(2, 0.9, _square(10, 10, 30, 30))])
    relaxed = SemanticSegmenter(_cfg(latency_budget_ms=0.0), model=model, device="cpu")
    assert not relaxed.segment(np.zeros((H, W), dtype=np.uint8)).skipped
    strict = SemanticSegmenter(_cfg(latency_budget_ms=0.0, enforce_latency_budget=True), model=model, device="cpu")
    res = strict.segment(np.zeros((H, W), dtype=np.uint8))
    assert res.skipped and res.skip_reason == "latency"


def test_frame_without_dynamic_objects_is_not_skipped():
    res = SemanticSegmenter(_cfg(tau_conf=0.99), model=FakeYOLO([]), device="cpu").segment(np.zeros((H, W), dtype=np.uint8))
    assert not res.skipped
    assert (res.labels == IGNORE_LABEL).all()


# ---------------------------------------------------------------- offline cache (FR-12)
def test_offline_cache_roundtrip_bypasses_inference(tmp_path: Path):
    model = FakeYOLO([(7, 0.88, _square(5, 5, 25, 45))])
    writer = SemanticSegmenter(_cfg(), model=model, device="cpu", offline_dir=tmp_path / "09")
    res = writer.segment(np.zeros((H, W), dtype=np.uint8))
    path = writer.save_cached(3, res)
    assert path.exists() and path.with_suffix(".png").exists()

    reader = SemanticSegmenter(_cfg(), model=ExplodingModel([]), device="cpu", offline_dir=tmp_path / "09")
    cached = reader.segment(np.zeros((H, W), dtype=np.uint8), frame_idx=3)
    assert cached.source == "cache"
    np.testing.assert_array_equal(cached.labels, res.labels)
    np.testing.assert_allclose(cached.confidence, res.confidence, atol=1e-3)  # stored as float16


def test_cache_shape_mismatch_raises(tmp_path: Path):
    seg = SemanticSegmenter(_cfg(), model=FakeYOLO([]), device="cpu", offline_dir=tmp_path)
    seg.save_cached(0, empty_result(H, W))
    with pytest.raises(ValueError):
        seg.segment(np.zeros((H + 1, W), dtype=np.uint8), frame_idx=0)


# ---------------------------------------------------------------- dynamic mask (FR-11, IR-4)
def _label_map() -> tuple[np.ndarray, np.ndarray]:
    labels = np.full((H, W), IGNORE_LABEL, dtype=np.uint8)
    conf = np.zeros((H, W), dtype=np.float32)
    labels[10:20, 10:20] = CITYSCAPES_NAME_TO_ID["car"]
    conf[10:20, 10:20] = 0.9
    labels[30:40, 50:60] = CITYSCAPES_NAME_TO_ID["building"]  # static class -> never dynamic
    conf[30:40, 50:60] = 0.8
    return labels, conf


def test_build_mask_contract():
    labels, conf = _label_map()
    M, C, P = build_mask(labels, conf, _cfg())
    assert M.dtype == bool and C.dtype == np.float32 and P.dtype == np.float32
    assert M.shape == C.shape == P.shape == (H, W)
    assert M[15, 15] and not M[35, 55] and not M[0, 0]
    assert C[15, 15] == pytest.approx(0.9) and C[35, 55] == 0.0
    assert P.min() >= 0.0 and P.max() <= 1.0
    assert mask_ratio(M) == pytest.approx(100 / (H * W))


def test_build_mask_respects_class_subset_and_dilation():
    labels, conf = _label_map()
    labels[45:50, 90:95] = CITYSCAPES_NAME_TO_ID["person"]
    conf[45:50, 90:95] = 0.7
    M_car, _, _ = build_mask(labels, conf, _cfg(classes=["car"]))  # ablation A1: D = {car}
    assert M_car[15, 15] and not M_car[47, 92]
    assert dynamic_class_ids(_cfg(classes=["car"])) == [CITYSCAPES_NAME_TO_ID["car"]]

    M0, _, _ = build_mask(labels, conf, _cfg(dilation=0))
    M2, C2, _ = build_mask(labels, conf, _cfg(dilation=2))  # ablation A2: r = 2 px
    assert M2.sum() > M0.sum()
    assert M2[9, 15] and C2[9, 15] == pytest.approx(0.9)  # boundary inherits instance confidence


def test_build_mask_shape_mismatch_raises():
    with pytest.raises(ValueError):
        build_mask(np.zeros((H, W), dtype=np.uint8), np.zeros((H, W + 1), dtype=np.float32), _cfg())


def test_sample_at_keypoints():
    labels, _ = _label_map()
    pts = np.array([[15.2, 14.8], [55, 35], [500, 500]])
    vals = sample_at(labels, pts, fill_value=IGNORE_LABEL)
    assert vals.tolist() == [CITYSCAPES_NAME_TO_ID["car"], CITYSCAPES_NAME_TO_ID["building"], IGNORE_LABEL]


# ---------------------------------------------------------------- optional real-model integration
@pytest.mark.skipif(
    not (Path("YOLOv8_Cityscapes.pt").exists() and os.environ.get("RUN_YOLO_TESTS") == "1"),
    reason="Set RUN_YOLO_TESTS=1 and provide YOLOv8_Cityscapes.pt to run the real Cityscapes integration test",
)
def test_real_yolov8_cityscapes_on_kitti_frame():
    img_path = Path("data/sequences/01/image_0/000000.png")
    if not img_path.exists():
        pytest.skip("KITTI sequence 01 not available")
    import cv2

    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    seg = SemanticSegmenter(_cfg(threshold=0.25, model="YOLOv8_Cityscapes.pt"))
    res = seg.segment(img)
    assert res.labels.shape == img.shape
    assert seg.is_cityscapes
    # Road should be detected on road frames
    assert CITYSCAPES_NAME_TO_ID["road"] in res.labels
    M, C, P = build_mask_from_result(res, _cfg())
    # Road pixels must not be marked dynamic
    road_mask = (res.labels == CITYSCAPES_NAME_TO_ID["road"])
    assert not np.any(M & road_mask)
