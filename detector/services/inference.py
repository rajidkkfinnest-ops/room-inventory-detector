"""YOLO inference wrapper.

The model is loaded once per process (see ``DetectorConfig.ready``) and shared
across requests. If fine-tuned weights are not present yet, the COCO-pretrained
baseline is used and its labels are mapped onto our classes, so the app works
from day one (milestone M1).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from django.conf import settings

from detector.classes import COCO_TO_ROOM, ROOM_CLASSES, normalize_label

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    cls: str
    confidence: float
    box: list[int]  # [x1, y1, x2, y2] in pixels

    def to_dict(self) -> dict:
        return {"class": self.cls, "confidence": self.confidence, "box": self.box}


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    inference_ms: int = 0

    @property
    def counts(self) -> dict[str, int]:
        counter = Counter(d.cls for d in self.detections)
        # Stable, human-friendly order: the order of ROOM_CLASSES.
        return {c: counter[c] for c in ROOM_CLASSES if counter[c]}


class YoloDetector:
    def __init__(
        self,
        weights: str | Path,
        baseline_weights: str = "yolov8n.pt",
        confidence: float = 0.4,
        image_size: int = 640,
    ):
        from ultralytics import YOLO  # heavy import, keep it lazy

        weights = Path(weights)
        if weights.is_file():
            self.model = YOLO(str(weights))
            self.mode = "fine-tuned"
            self.model_name = weights.name
            label_map = {i: normalize_label(n) for i, n in self.model.names.items()}
        else:
            logger.warning(
                "Fine-tuned weights not found at %s; using COCO baseline %s", weights, baseline_weights
            )
            self.model = YOLO(baseline_weights)
            self.mode = "baseline"
            self.model_name = Path(baseline_weights).name
            label_map = {i: COCO_TO_ROOM.get(n) for i, n in self.model.names.items()}

        # model class id -> our class name, only for classes we care about
        self.label_map: dict[int, str] = {i: n for i, n in label_map.items() if n}
        self.confidence = confidence
        self.image_size = image_size
        self._lock = threading.Lock()

        # Warm-up so the first real request isn't slow.
        self.detect(np.zeros((image_size, image_size, 3), dtype=np.uint8))
        logger.info("Detector ready (%s, %s): %s", self.mode, self.model_name, sorted(set(self.label_map.values())))

    def detect(self, image_bgr: np.ndarray) -> DetectionResult:
        start = time.perf_counter()
        with self._lock:  # ultralytics predictors are not thread-safe
            result = self.model.predict(
                image_bgr,
                conf=self.confidence,
                imgsz=self.image_size,
                classes=list(self.label_map),
                verbose=False,
            )[0]
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        detections: list[Detection] = []
        boxes = result.boxes
        for cls_id, conf, xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
        ):
            name = self.label_map.get(int(cls_id))
            if name is None or conf < self.confidence:
                continue
            detections.append(Detection(name, round(float(conf), 2), [int(round(v)) for v in xyxy]))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return DetectionResult(detections=detections, inference_ms=elapsed_ms)

    def info(self) -> dict:
        return {
            "mode": self.mode,
            "model": self.model_name,
            "classes": sorted(set(self.label_map.values()), key=ROOM_CLASSES.index),
            "confidence_threshold": self.confidence,
        }


_detector: YoloDetector | None = None
_detector_lock = threading.Lock()


def get_detector() -> YoloDetector:
    """Return the process-wide detector, loading it on first use."""
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = YoloDetector(
                    weights=settings.MODEL_WEIGHTS,
                    baseline_weights=settings.BASELINE_WEIGHTS,
                    confidence=settings.CONFIDENCE_THRESHOLD,
                    image_size=settings.INFERENCE_IMAGE_SIZE,
                )
    return _detector


__all__ = ["Detection", "DetectionResult", "YoloDetector", "get_detector", "asdict"]
