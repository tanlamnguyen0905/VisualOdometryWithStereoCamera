"""Real-time instance-aware semantic segmentation (YOLOv8s-Seg) with offline cache and skip guard.

Produces synchronized `(H, W)` per-pixel class `labels` (semantic level), `confidence`, and
`instance_ids` (instance level) consumed by downstream masking, 3-frame voting, ICP compensation,
and object-size depth priors.

Label space:
    Output labels follow the **Cityscapes trainId** convention used across the project
    (`stereo_vo/pose_estimation.py::CITYSCAPES_NAME_TO_ID`). YOLOv8-Seg is trained on COCO,
    so only the dynamic classes are mapped (person -> 11, car -> 13, truck -> 14, bus -> 15,
    train -> 16, motorcycle -> 17, bicycle -> 18). Every other pixel is `IGNORE_LABEL = 255`
    (COCO has no `road / building / pole` classes).

Offline cache layout:
    data/masks/<seq_name>/<frame:06d>.npz   -> labels (uint8), confidence (float16), instance_ids (int32)
    data/masks/<seq_name>/<frame:06d>.png   -> binary dynamic-mask preview (0 / 255)

CLI (offline mask precomputation):
    python -m semantic.segmentation --config configs/hard_temporal.yaml --seq data/sequences/09 --offline
    python -m semantic.segmentation --config configs/hard_temporal.yaml --seq data/sequences/09 --offline --frames 0:200
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

# Cityscapes trainIds (19 classes) — kept in sync with stereo_vo/pose_estimation.py
CITYSCAPES_CLASSES: tuple[str, ...] = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle",
)

# Cityscapes stuff classes (background surfaces) vs things (foreground movable instances)
CITYSCAPES_STUFF_IDS: set[int] = {
    0,   # road
    1,   # sidewalk
    2,   # building
    3,   # wall
    4,   # fence
    8,   # vegetation
    9,   # terrain
    10,  # sky
}
CITYSCAPES_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CITYSCAPES_CLASSES)}
IGNORE_LABEL: int = 255

# COCO class name -> Cityscapes trainId (only classes that exist in both label spaces)
COCO_TO_CITYSCAPES_NAME: dict[str, str] = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
}

DEFAULT_DYNAMIC_CLASSES: tuple[str, ...] = ("person", "car", "truck", "bus", "motorcycle", "bicycle")


@dataclass
class SegmentationResult:
    """Per-frame segmentation output.

    Attributes:
        labels: `(H, W)` uint8 Cityscapes trainId map (`255` = unknown / not segmented).
        confidence: `(H, W)` float32 per-pixel confidence `c(x, y) in [0, 1]` (0 where unlabeled).
        instance_ids: `(H, W)` int32 instance index map (`0` = background, `1..N` = instances).
        latency_ms: Inference wall-clock time in milliseconds (0 when loaded from cache).
        source: `"online"`, `"cache"`, or `"disabled"`.
        skipped: True if the confidence/latency guard fell back to geometric-only VO.
        skip_reason: `""`, `"low_confidence"`, `"latency"`, or `"disabled"`.
        num_instances: Number of detected instances retained.
    """

    labels: np.ndarray
    confidence: np.ndarray
    instance_ids: np.ndarray
    latency_ms: float = 0.0
    source: str = "online"
    skipped: bool = False
    skip_reason: str = ""
    num_instances: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        """Return `(H, W)` of the segmentation maps."""
        return int(self.labels.shape[0]), int(self.labels.shape[1])


def _to_numpy(x: Any) -> np.ndarray:
    """Convert a torch tensor / list / numpy array to a numpy array (no gradient)."""
    if x is None:
        return np.empty((0,))
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        return np.asarray(x.numpy())
    return np.asarray(x)


def get_semantic_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the `semantic` sub-dict of a full config (or the dict itself if already flat)."""
    if isinstance(cfg, Mapping) and isinstance(cfg.get("semantic"), Mapping):
        return cfg["semantic"]
    return cfg if isinstance(cfg, Mapping) else {}


def mask_for_class_ids(labels: np.ndarray, class_ids: Iterable[int]) -> np.ndarray:
    """Return a boolean mask where `labels` matches any ID in `class_ids` (O(1) LUT for uint8)."""
    arr = np.asarray(labels)
    id_list = [int(cid) for cid in class_ids]
    if not id_list:
        return np.zeros(arr.shape, dtype=bool)
    if arr.dtype == np.uint8:
        lut = np.zeros(256, dtype=bool)
        for cid in id_list:
            if 0 <= cid < 256:
                lut[cid] = True
        return lut[arr]
    return np.isin(arr, id_list)


def empty_result(height: int, width: int, source: str = "disabled", skip_reason: str = "disabled") -> SegmentationResult:
    """Create an all-unknown result used when semantics are disabled or skipped.

    Args:
        height: Image height `H`.
        width: Image width `W`.
        source: Value for `SegmentationResult.source`.
        skip_reason: Value for `SegmentationResult.skip_reason`.

    Returns:
        `SegmentationResult` with `labels == 255`, zero confidence, and `skipped=True`.
    """
    return SegmentationResult(
        labels=np.full((height, width), IGNORE_LABEL, dtype=np.uint8),
        confidence=np.zeros((height, width), dtype=np.float32),
        instance_ids=np.zeros((height, width), dtype=np.int32),
        source=source,
        skipped=True,
        skip_reason=skip_reason,
    )


class SemanticSegmenter:
    """YOLOv8-Seg wrapper producing Cityscapes-style label / confidence maps.

    Args:
        cfg: Full YAML config (uses the `semantic` section) or the `semantic` sub-dict. Keys:
            - `model` (str): checkpoint name/path, e.g. `yolov8s-seg.pt`.
            - `classes` (list[str]): dynamic classes to detect (default 6 classes).
            - `threshold` (float): detection confidence threshold (default 0.5).
            - `iou` (float): NMS IoU threshold (default 0.5).
            - `tau_conf` (float): skip if `mean(C[M==1]) < tau_conf` (default 0.3).
            - `latency_budget_ms` (float): budget (default 40.0).
            - `enforce_latency_budget` (bool): skip frames exceeding the budget (default False,
              latency is always logged; use the offline cache for budget-free experiments).
            - `imgsz` (int): inference size (default 640).
        device: Torch device string (`"cuda:0"`, `"cpu"`); auto-detected when None.
        offline_dir: Optional cache directory (`data/masks/<seq>`); cached frames bypass inference.
        model: Optional pre-built model object (dependency injection for tests).
    """

    def __init__(
        self,
        cfg: Mapping[str, Any],
        device: Optional[str] = None,
        offline_dir: Optional[Path | str] = None,
        model: Any = None,
    ) -> None:
        sem = get_semantic_cfg(cfg)
        path_cfg = cfg.get("path", {}) if isinstance(cfg, Mapping) and isinstance(cfg.get("path"), Mapping) else {}
        raw_model_dir = path_cfg.get("model")
        self.model_dir: Optional[Path] = Path(str(raw_model_dir)) if raw_model_dir else None
        self.model_name = str(sem.get("model", "yolov8s-seg.pt"))
        self.classes = [str(c).lower().strip() for c in sem.get("classes", DEFAULT_DYNAMIC_CLASSES)]
        self.threshold = float(sem.get("threshold", 0.5))
        self.iou = float(sem.get("iou", 0.5))
        self.tau_conf = float(sem.get("tau_conf", 0.3))
        self.latency_budget_ms = float(sem.get("latency_budget_ms", 40.0))
        self.enforce_latency_budget = bool(sem.get("enforce_latency_budget", False))
        self.imgsz = int(sem.get("imgsz", 640))
        self.offline_dir = Path(offline_dir) if offline_dir is not None else None
        self.device = device
        self._model = model
        self.is_cityscapes: bool = False
        self._predict_classes: Optional[list[int]] = None
        self._model_to_cs: dict[int, int] = {}
        self._model_names: dict[int, str] = {}
        if model is not None:
            self._resolve_classes()

    # ------------------------------------------------------------------ model management
    def _resolve_device(self) -> str:
        """Pick `cuda:0` when available, else `cpu`."""
        if self.device:
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            return "cpu"

    def _ensure_model(self) -> Any:
        """Lazily load the Ultralytics YOLO model and resolve class IDs.

        Returns:
            The loaded model object.
        """
        if self._model is None:
            os.environ.setdefault("YOLO_OFFLINE", "True")
            from ultralytics import YOLO

            candidates: list[Path] = []
            if self.model_dir is not None:
                candidates.extend([
                    self.model_dir / self.model_name,
                    self.model_dir / f"{self.model_name}.pt",
                    self.model_dir / "yolov8s-seg.pt",
                ])
            candidates.extend([
                Path(self.model_name),
                Path(f"{self.model_name}.pt"),
                Path("yolov8s-seg.pt"),
            ])

            weights = self.model_name
            for candidate in candidates:
                if candidate.is_file():
                    weights = str(candidate)
                    break

            self._model = YOLO(weights)
            self.device = self._resolve_device()
            self._resolve_classes()
        return self._model

    def _resolve_classes(self) -> None:
        """Map model class IDs to Cityscapes trainIds.

        Supports both:
        1. Native Cityscapes models (e.g. YOLOv8_Cityscapes.pt with 19 classes including road, building, pole).
        2. COCO-pretrained models (maps dynamic subset, rest remain unknown).
        """
        names_raw = getattr(self._model, "names", {}) or {}
        names = dict(enumerate(names_raw)) if isinstance(names_raw, (list, tuple)) else dict(names_raw)
        self._model_names = {int(k): str(v).lower() for k, v in names.items()}

        # Detect native Cityscapes model (has 'road' and 'building')
        self.is_cityscapes = ("road" in self._model_names.values() and "building" in self._model_names.values())

        self._model_to_cs = {}
        if self.is_cityscapes:
            for cid, name in self._model_names.items():
                if name in CITYSCAPES_NAME_TO_ID:
                    self._model_to_cs[cid] = CITYSCAPES_NAME_TO_ID[name]
            # Cityscapes model segments both static and dynamic classes
            self._predict_classes = None
        else:
            ids: list[int] = []
            for cid, name in self._model_names.items():
                if name in self.classes and name in COCO_TO_CITYSCAPES_NAME:
                    ids.append(cid)
                    self._model_to_cs[cid] = CITYSCAPES_NAME_TO_ID[COCO_TO_CITYSCAPES_NAME[name]]
            if not ids:
                raise ValueError(f"None of the requested classes {self.classes} exist in model classes {list(self._model_names.values())[:10]}...")
            self._predict_classes = sorted(ids)

    def warmup(self, height: int = 376, width: int = 1241) -> None:
        """Run one dummy inference so CUDA kernel compilation does not pollute latency logs."""
        self._infer(np.zeros((height, width, 3), dtype=np.uint8))

    # ------------------------------------------------------------------ offline cache
    def cache_path(self, frame_idx: int) -> Optional[Path]:
        """Return the `.npz` cache path for a frame, or None when no cache dir is configured."""
        if self.offline_dir is None:
            return None
        return self.offline_dir / f"{int(frame_idx):06d}.npz"

    def load_cached(self, frame_idx: int) -> Optional[SegmentationResult]:
        """Load a cached segmentation result if present.

        Args:
            frame_idx: Frame index.

        Returns:
            `SegmentationResult` with `source="cache"` (guard re-applied), or None if not cached.
        """
        path = self.cache_path(frame_idx)
        if path is None or not path.exists():
            return None
        with np.load(path) as data:
            labels = data["labels"].astype(np.uint8)
            conf = data["confidence"].astype(np.float32)
            inst = data["instance_ids"].astype(np.int32) if "instance_ids" in data else np.zeros(labels.shape, dtype=np.int32)
        result = SegmentationResult(
            labels=labels,
            confidence=conf,
            instance_ids=inst,
            source="cache",
            num_instances=int(inst.max()) if inst.size else 0,
        )
        self._apply_guard(result)
        return result

    def save_cached(self, frame_idx: int, result: SegmentationResult) -> Path:
        """Save a segmentation result to `<offline_dir>/<frame>.npz` plus a binary `.png` preview.

        Args:
            frame_idx: Frame index.
            result: Segmentation result to persist (raw maps, guard flags are recomputed on load).

        Returns:
            Path to the written `.npz` file.
        """
        if self.offline_dir is None:
            raise ValueError("offline_dir is not configured")
        self.offline_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_path(frame_idx)
        assert path is not None
        np.savez_compressed(
            path,
            labels=result.labels.astype(np.uint8),
            confidence=result.confidence.astype(np.float16),
            instance_ids=result.instance_ids.astype(np.int32),
        )
        if cv2 is not None:
            preview = np.where(result.labels != IGNORE_LABEL, 255, 0).astype(np.uint8)
            cv2.imwrite(str(path.with_suffix(".png")), preview)
        return path

    # ------------------------------------------------------------------ inference
    def _infer(self, image_bgr: np.ndarray) -> list[Any]:
        """Run YOLO prediction."""
        model = self._ensure_model()
        return model.predict(
            source=image_bgr,
            classes=self._predict_classes,
            conf=self.threshold,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

    def _rasterize(self, result: Any, height: int, width: int) -> SegmentationResult:
        """Convert an Ultralytics result into label / confidence / instance maps.

        Instances are painted in ascending confidence order so that, where masks overlap,
        the most confident instance owns the pixel.
        """
        labels = np.full((height, width), IGNORE_LABEL, dtype=np.uint8)
        conf_map = np.zeros((height, width), dtype=np.float32)
        inst_map = np.zeros((height, width), dtype=np.int32)
        counts: dict[str, int] = {}

        boxes = getattr(result, "boxes", None)
        masks = getattr(result, "masks", None)
        if boxes is None or masks is None or len(getattr(masks, "xy", [])) == 0:
            return SegmentationResult(labels, conf_map, inst_map, class_counts=counts)

        cls_arr = _to_numpy(boxes.cls).reshape(-1).astype(np.int64)
        conf_arr = _to_numpy(boxes.conf).reshape(-1).astype(np.float32)
        polys = list(masks.xy)
        n = min(len(cls_arr), len(conf_arr), len(polys))

        # Sort order: background stuff classes painted first, foreground instances (things)
        # painted second; within each category, higher confidence paints on top.
        priority = []
        for idx in range(n):
            model_cid = int(cls_arr[idx])
            cs_id = self._model_to_cs.get(model_cid, IGNORE_LABEL)
            is_foreground = 0 if cs_id in CITYSCAPES_STUFF_IDS else 1
            priority.append((is_foreground, float(conf_arr[idx])))

        # Lexicographical argsort: (is_foreground, conf)
        order = sorted(range(n), key=lambda i: priority[i])
        inst_counter = 0
        for idx in order:
            model_cid = int(cls_arr[idx])
            cs_id = self._model_to_cs.get(model_cid)
            poly = np.asarray(polys[idx], dtype=np.float64)
            if cs_id is None or poly.ndim != 2 or len(poly) < 3:
                continue
            poly_i32 = np.round(poly).astype(np.int32)
            x0 = max(0, int(poly_i32[:, 0].min()))
            y0 = max(0, int(poly_i32[:, 1].min()))
            x1 = min(width - 1, int(poly_i32[:, 0].max()))
            y1 = min(height - 1, int(poly_i32[:, 1].max()))
            if x1 < x0 or y1 < y0:
                continue

            if cv2 is not None:
                # Direct in-place rasterization (order is already sorted back-to-front by priority)
                inst_counter += 1
                pts_poly = [poly_i32]
                cv2.fillPoly(labels, pts_poly, int(cs_id))
                cv2.fillPoly(conf_map, pts_poly, float(conf_arr[idx]))
                cv2.fillPoly(inst_map, pts_poly, int(inst_counter))
            else:  # pragma: no cover - bounding-box fallback without OpenCV
                inst_counter += 1
                labels[y0 : y1 + 1, x0 : x1 + 1] = cs_id
                conf_map[y0 : y1 + 1, x0 : x1 + 1] = float(conf_arr[idx])
                inst_map[y0 : y1 + 1, x0 : x1 + 1] = inst_counter
            name = self._model_names.get(model_cid, str(model_cid))
            counts[name] = counts.get(name, 0) + 1

        return SegmentationResult(labels, conf_map, inst_map, num_instances=inst_counter, class_counts=counts)

    # ------------------------------------------------------------------ skip guard
    def _apply_guard(self, result: SegmentationResult) -> None:
        """Apply the confidence / latency skip guard in-place.

        Skips when mean confidence on dynamic pixels < tau_conf or latency > budget.
        Frames without any dynamic pixel are not skipped.
        """
        dyn_ids = {CITYSCAPES_NAME_TO_ID[c] for c in self.classes if c in CITYSCAPES_NAME_TO_ID}
        dyn = mask_for_class_ids(result.labels, dyn_ids)
        if np.any(dyn) and float(np.mean(result.confidence[dyn])) < self.tau_conf:
            result.skipped, result.skip_reason = True, "low_confidence"
            return
        if self.enforce_latency_budget and result.source == "online" and result.latency_ms > self.latency_budget_ms:
            result.skipped, result.skip_reason = True, "latency"
            return
        result.skipped, result.skip_reason = False, ""

    # ------------------------------------------------------------------ public API
    def segment(self, image: np.ndarray, frame_idx: Optional[int] = None) -> SegmentationResult:
        """Segment one frame (cache first, then online inference) and apply the guard.

        Args:
            image: `(H, W)` grayscale or `(H, W, 3)` BGR uint8 image (KITTI `image_0` is grayscale).
            frame_idx: Optional frame index used for the offline cache lookup.

        Returns:
            `SegmentationResult` with maps at the **original** image resolution `(H, W)`.
        """
        if frame_idx is not None:
            cached = self.load_cached(frame_idx)
            if cached is not None:
                if cached.shape != tuple(np.asarray(image).shape[:2]):
                    raise ValueError(f"Cached mask shape {cached.shape} != image shape {np.asarray(image).shape[:2]}")
                return cached

        arr = np.asarray(image)
        if arr.ndim == 2:
            img_bgr = np.repeat(arr[:, :, None], 3, axis=2) if cv2 is None else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            img_bgr = arr
        else:
            raise ValueError(f"Unsupported image shape {arr.shape}")
        height, width = img_bgr.shape[:2]

        t0 = time.perf_counter()
        preds = self._infer(img_bgr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        result = self._rasterize(preds[0], height, width) if preds else empty_result(height, width, "online", "")
        result.latency_ms = latency_ms
        result.source = "online"
        self._apply_guard(result)
        return result


def segment(image: np.ndarray, cfg: Mapping[str, Any], segmenter: Optional[SemanticSegmenter] = None) -> SegmentationResult:
    """Functional convenience wrapper around `SemanticSegmenter.segment`.

    Args:
        image: Input grayscale or BGR image.
        cfg: Full YAML config or `semantic` sub-dict.
        segmenter: Optional reusable segmenter (recommended; avoids reloading the model).

    Returns:
        `SegmentationResult` for the frame.
    """
    seg = segmenter if segmenter is not None else SemanticSegmenter(cfg)
    return seg.segment(image)


# ---------------------------------------------------------------------- CLI
def _parse_frames(spec: Optional[str], total: int) -> tuple[int, int]:
    """Parse `start:end` frame spec into an inclusive-exclusive range clipped to `[0, total]`."""
    if not spec:
        return 0, total
    start_s, _, end_s = spec.partition(":")
    start = max(0, int(start_s)) if start_s else 0
    end = min(total, int(end_s)) if end_s else total
    return start, end


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry: precompute offline masks for a KITTI sequence (`--offline`)."""
    import yaml

    from stereo_vo.dataset import KittiStereoSequence

    parser = argparse.ArgumentParser(description="YOLOv8-Seg offline mask precomputation.")
    parser.add_argument("--config", type=Path, default=Path("configs/hard_temporal.yaml"))
    parser.add_argument("--seq", type=Path, required=True, help="KITTI sequence dir, e.g. data/sequences/09")
    parser.add_argument("--offline", action="store_true", help="Write masks to the cache directory")
    parser.add_argument("--out", type=Path, default=Path("data/masks"), help="Cache root (default data/masks)")
    parser.add_argument("--frames", type=str, default=None, help="Frame range start:end")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Recompute frames already cached")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    seq = KittiStereoSequence(args.seq)
    seq_name = args.seq.resolve().name
    cache_dir = args.out / seq_name
    seg = SemanticSegmenter(cfg, device=args.device, offline_dir=cache_dir if args.offline else None)
    start, end = _parse_frames(args.frames, len(seq))

    print(f"[*] Sequence {seq_name}: frames {start}..{end - 1} | model={seg.model_name} | cache={cache_dir if args.offline else 'off'}")
    img0, _ = seq.load_image_pair(start)
    seg._ensure_model()
    seg.warmup(*img0.shape[:2])

    latencies: list[float] = []
    n_skipped = 0
    for idx in range(start, end):
        if args.offline and not args.overwrite and seg.cache_path(idx) is not None and seg.cache_path(idx).exists():  # type: ignore[union-attr]
            continue
        img_l, _ = seq.load_image_pair(idx)
        # Bypass cache lookup so --overwrite really recomputes
        res = seg.segment(img_l, frame_idx=None)
        latencies.append(res.latency_ms)
        n_skipped += int(res.skipped)
        if args.offline:
            seg.save_cached(idx, res)
        if (idx - start) % 50 == 0 or idx == end - 1:
            print(f"  frame {idx:06d} | {res.latency_ms:6.1f} ms | instances={res.num_instances:2d} | skipped={res.skipped} {res.skip_reason}")

    if latencies:
        lat = np.asarray(latencies)
        print(f"[+] Done: {len(lat)} frames | mean {lat.mean():.1f} ms | p95 {np.percentile(lat, 95):.1f} ms | skipped {n_skipped}")
    else:
        print("[+] Nothing to do (all frames already cached; use --overwrite to recompute)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
