import uuid

from django.db import models


def upload_path(instance, filename):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "jpg"
    return f"uploads/{uuid.uuid4().hex}.{ext}"


def result_path(instance, filename):
    return f"results/{uuid.uuid4().hex}.jpg"


class Inspection(models.Model):
    """One detection run on a photo or video (F6, F7)."""

    class Source(models.TextChoices):
        IMAGE = "image", "Image"
        VIDEO = "video", "Video"

    source = models.CharField(max_length=10, choices=Source.choices, default=Source.IMAGE)
    original_name = models.CharField(max_length=255, blank=True)
    # For videos, `image` holds the best (most furniture) frame.
    image = models.ImageField(upload_to=upload_path)
    annotated = models.ImageField(upload_to=result_path)
    counts = models.JSONField(default=dict)
    detections = models.JSONField(default=list)
    # Video only: [{"second": 3.0, "counts": {...}}, ...]
    frames = models.JSONField(default=list, blank=True)
    best_frame_second = models.FloatField(null=True, blank=True)
    inference_ms = models.PositiveIntegerField(default=0)
    model_name = models.CharField(max_length=100, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self):
        return f"#{self.pk} {self.source} {self.total_items} items"

    @property
    def total_items(self) -> int:
        return sum(self.counts.values())
