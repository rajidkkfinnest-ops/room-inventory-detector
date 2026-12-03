"""API tests. The YOLO model is replaced by a fake so tests are fast and need no weights."""

import io
import shutil
import tempfile
from unittest import mock

import cv2
import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from detector.classes import normalize_label
from detector.models import Inspection
from detector.services.inference import Detection, DetectionResult

TMP_MEDIA = tempfile.mkdtemp()


class FakeDetector:
    model_name = "fake.pt"
    mode = "fake"

    def __init__(self, detections=None):
        self.detections = detections if detections is not None else [
            Detection("chair", 0.91, [10, 10, 40, 60]),
            Detection("chair", 0.80, [50, 10, 80, 60]),
            Detection("sofa", 0.75, [5, 70, 120, 110]),
        ]

    def detect(self, image):
        return DetectionResult(detections=list(self.detections), inference_ms=12)

    def info(self):
        return {"mode": self.mode, "model": self.model_name, "classes": [], "confidence_threshold": 0.4}


def make_image(fmt="JPEG", size=(160, 120), name="room.jpg"):
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 180, 160)).save(buf, format=fmt)
    return SimpleUploadedFile(name, buf.getvalue(), content_type=f"image/{fmt.lower()}")


def make_video(seconds=3, fps=10):
    path = tempfile.mktemp(suffix=".avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for _ in range(seconds * fps):
        writer.write(np.full((48, 64, 3), 128, dtype=np.uint8))
    writer.release()
    with open(path, "rb") as fh:
        data = fh.read()
    return SimpleUploadedFile("room.avi", data, content_type="video/x-msvideo")


@override_settings(MEDIA_ROOT=TMP_MEDIA)
class DetectApiTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TMP_MEDIA, ignore_errors=True)

    def setUp(self):
        patcher = mock.patch("detector.api.get_detector", return_value=FakeDetector())
        self.fake = patcher.start()
        self.addCleanup(patcher.stop)

    # 1. valid image
    def test_valid_image_returns_counts_and_saves_inspection(self):
        res = self.client.post(reverse("api-detect"), {"image": make_image()})
        self.assertEqual(res.status_code, 201, res.content)
        body = res.json()
        self.assertEqual(body["counts"], {"chair": 2, "sofa": 1})
        self.assertEqual(len(body["detections"]), 3)
        self.assertEqual(body["detections"][0], {"class": "chair", "confidence": 0.91, "box": [10, 10, 40, 60]})
        self.assertEqual(body["inference_ms"], 12)
        self.assertTrue(body["image_url"].startswith("http"))
        self.assertTrue(body["annotated_url"].endswith(".jpg"))
        self.assertNotIn("message", body)
        self.assertEqual(Inspection.objects.count(), 1)

    def test_png_is_accepted(self):
        res = self.client.post(reverse("api-detect"), {"image": make_image("PNG", name="room.png")})
        self.assertEqual(res.status_code, 201, res.content)

    # 2. wrong file type
    def test_non_image_file_is_rejected(self):
        bad = SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain")
        res = self.client.post(reverse("api-detect"), {"image": bad})
        self.assertEqual(res.status_code, 400)
        self.assertIn("JPG or PNG", res.json()["error"])
        self.assertEqual(Inspection.objects.count(), 0)

    def test_fake_jpg_extension_is_rejected(self):
        bad = SimpleUploadedFile("room.jpg", b"definitely not a jpeg", content_type="image/jpeg")
        res = self.client.post(reverse("api-detect"), {"image": bad})
        self.assertEqual(res.status_code, 400)
        self.assertIn("not a valid image", res.json()["error"])

    def test_missing_file_is_rejected(self):
        res = self.client.post(reverse("api-detect"), {})
        self.assertEqual(res.status_code, 400)
        self.assertIn("No image", res.json()["error"])

    # 3. file too large
    @override_settings(MAX_IMAGE_BYTES=1024)
    def test_large_file_is_rejected(self):
        res = self.client.post(reverse("api-detect"), {"image": make_image(size=(800, 600))})
        self.assertEqual(res.status_code, 400)
        self.assertIn("too large", res.json()["error"])

    def test_image_with_no_furniture_has_message(self):
        self.fake.return_value = FakeDetector(detections=[])
        res = self.client.post(reverse("api-detect"), {"image": make_image()})
        self.assertEqual(res.status_code, 201)
        self.assertEqual(res.json()["counts"], {})
        self.assertIn("No furniture detected", res.json()["message"])

    # 4. history
    def test_history_list_and_detail(self):
        for _ in range(2):
            self.client.post(reverse("api-detect"), {"image": make_image()})
        res = self.client.get(reverse("api-history"))
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["count"], 2)
        first = data["results"][0]
        self.assertEqual(first["total_items"], 3)

        detail = self.client.get(reverse("api-history-detail", args=[first["id"]]))
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(len(detail.json()["detections"]), 3)

        self.assertEqual(self.client.get(reverse("api-history-detail", args=[9999])).status_code, 404)

    def test_video_returns_max_counts(self):
        res = self.client.post(reverse("api-detect-video"), {"video": make_video(seconds=3)})
        self.assertEqual(res.status_code, 201, res.content)
        body = res.json()
        self.assertEqual(body["counts"], {"chair": 2, "sofa": 1})
        self.assertEqual(body["frames_analyzed"], 3)  # 1 frame per second

    @override_settings(MAX_VIDEO_SECONDS=1)
    def test_long_video_is_rejected(self):
        res = self.client.post(reverse("api-detect-video"), {"video": make_video(seconds=3)})
        self.assertEqual(res.status_code, 400)
        self.assertIn("Maximum length", res.json()["error"])

    def test_pages_render(self):
        self.client.post(reverse("api-detect"), {"image": make_image()})
        self.assertEqual(self.client.get(reverse("index")).status_code, 200)
        self.assertContains(self.client.get(reverse("history")), "chair: 2")
        pk = Inspection.objects.first().pk
        self.assertContains(self.client.get(reverse("inspection-detail", args=[pk])), "Inventory")


class LabelTests(TestCase):
    def test_normalize_label(self):
        self.assertEqual(normalize_label("Couch"), "sofa")
        self.assertEqual(normalize_label("washing machine"), "washing_machine")
        self.assertEqual(normalize_label("chair"), "chair")
        self.assertIsNone(normalize_label("toilet"))
