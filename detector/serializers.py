from rest_framework import serializers

from detector.models import Inspection


class _FileUrlField(serializers.Field):
    """Absolute URL for a FileField (S3 URLs are already absolute)."""

    def __init__(self, **kwargs):
        kwargs["source"] = kwargs.get("source", None)
        kwargs["read_only"] = True
        super().__init__(**kwargs)

    def to_representation(self, value):
        if not value:
            return None
        url = value.url
        request = self.context.get("request")
        return request.build_absolute_uri(url) if request and url.startswith("/") else url


class InspectionListSerializer(serializers.ModelSerializer):
    image_url = _FileUrlField(source="image")
    annotated_url = _FileUrlField(source="annotated")
    total_items = serializers.IntegerField(read_only=True)

    class Meta:
        model = Inspection
        fields = [
            "id", "source", "original_name", "image_url", "annotated_url",
            "counts", "total_items", "inference_ms", "created_at",
        ]


class InspectionDetailSerializer(InspectionListSerializer):
    class Meta(InspectionListSerializer.Meta):
        fields = InspectionListSerializer.Meta.fields + [
            "detections", "frames", "best_frame_second", "model_name",
        ]
