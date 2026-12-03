"""Upload validation: file type, size and decodability (F1, F9, security NFR)."""

from __future__ import annotations

import io
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np
from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_FORMATS = {"JPEG", "PNG"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


class UploadError(ValueError):
    """Raised with a user-facing message when an upload is rejected."""


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):.0f} MB"


def load_image(upload: UploadedFile | None) -> tuple[np.ndarray, bytes, str]:
    """Validate an uploaded image and return (BGR array, raw bytes, extension)."""
    if upload is None:
        raise UploadError("No image provided. Send the file in the 'image' field.")

    ext = os.path.splitext(upload.name or "")[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        raise UploadError("Unsupported file type. Please upload a JPG or PNG image.")
    if upload.size > settings.MAX_IMAGE_BYTES:
        raise UploadError(
            f"Image is too large ({upload.size / (1024 * 1024):.1f} MB). "
            f"Maximum size is {_mb(settings.MAX_IMAGE_BYTES)}."
        )

    data = upload.read()
    try:
        # Check the real content, not just the extension.
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()
        if fmt not in IMAGE_FORMATS:
            raise UploadError("Unsupported file type. Please upload a JPG or PNG image.")
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")  # honour phone rotation
            rgb = np.asarray(img)
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise UploadError("The file is not a valid image.") from exc

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, data, ".png" if fmt == "PNG" else ".jpg"


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


@contextmanager
def open_video(upload: UploadedFile | None):
    """Validate an uploaded video, spill it to a temp file and yield VideoInfo."""
    if upload is None:
        raise UploadError("No video provided. Send the file in the 'video' field.")
    ext = os.path.splitext(upload.name or "")[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        raise UploadError("Unsupported video type. Please upload MP4, MOV, AVI, MKV or WEBM.")
    if upload.size > settings.MAX_VIDEO_BYTES:
        raise UploadError(f"Video is too large. Maximum size is {_mb(settings.MAX_VIDEO_BYTES)}.")

    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as fh:
            for chunk in upload.chunks():
                fh.write(chunk)

        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                raise UploadError("The file is not a readable video.")
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
        if fps <= 0 or frames <= 0:
            raise UploadError("The file is not a readable video.")

        info = VideoInfo(path=path, fps=fps, frame_count=frames)
        if info.duration > settings.MAX_VIDEO_SECONDS + 0.5:
            raise UploadError(
                f"Video is {info.duration:.0f} s long. Maximum length is {settings.MAX_VIDEO_SECONDS} s."
            )
        yield info
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
