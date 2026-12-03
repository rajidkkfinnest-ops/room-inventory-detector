"""Video support (F9, F10): sample 1 frame per second and report the per-class
maximum count seen in any single frame. No tracking across frames (non-goal)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from detector.classes import ROOM_CLASSES
from detector.services.inference import DetectionResult, YoloDetector


@dataclass
class FrameResult:
    second: float
    counts: dict[str, int]
    result: DetectionResult


@dataclass
class VideoResult:
    frames: list[FrameResult] = field(default_factory=list)
    max_counts: dict[str, int] = field(default_factory=dict)
    best_frame: FrameResult | None = None
    best_frame_image: np.ndarray | None = None
    inference_ms: int = 0


def analyze_video(path: str, fps: float, detector: YoloDetector, sample_fps: float = 1.0) -> VideoResult:
    step = max(1, int(round(fps / sample_fps)))
    out = VideoResult()
    cap = cv2.VideoCapture(path)
    try:
        index = 0
        while True:
            if not cap.grab():
                break
            if index % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    res = detector.detect(frame)
                    fr = FrameResult(second=round(index / fps, 1), counts=res.counts, result=res)
                    out.frames.append(fr)
                    out.inference_ms += res.inference_ms
                    for cls, n in fr.counts.items():
                        out.max_counts[cls] = max(out.max_counts.get(cls, 0), n)
                    if out.best_frame is None or len(res.detections) > len(out.best_frame.result.detections):
                        out.best_frame, out.best_frame_image = fr, frame
            index += 1
    finally:
        cap.release()

    out.max_counts = {c: out.max_counts[c] for c in ROOM_CLASSES if c in out.max_counts}
    return out
