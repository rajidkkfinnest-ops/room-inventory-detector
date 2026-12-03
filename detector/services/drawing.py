"""Draw labelled bounding boxes on an image (F4)."""

import cv2
import numpy as np

from detector.classes import ROOM_CLASSES
from detector.services.inference import Detection

# One distinct BGR colour per class.
_PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
    (10, 249, 72), (23, 204, 146), (134, 219, 61), (211, 188, 0),
]
COLORS = {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(ROOM_CLASSES)}


def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = image_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.5, min(w, h) / 900)
    thickness = max(2, int(round(2 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        x1, y1, x2, y2 = det.box
        color = COLORS.get(det.cls, (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.cls} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, 0.6 * scale, max(1, thickness - 1))
        ty = y1 - 4 if y1 - th - baseline - 4 > 0 else y1 + th + baseline + 4
        cv2.rectangle(out, (x1, ty - th - baseline), (x1 + tw + 4, ty + baseline // 2), color, -1)
        cv2.putText(out, label, (x1 + 2, ty - 2), font, 0.6 * scale, (255, 255, 255),
                    max(1, thickness - 1), cv2.LINE_AA)
    return out


def encode_jpeg(image_bgr: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode image")
    return buf.tobytes()
