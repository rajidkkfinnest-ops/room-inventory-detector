"""REST API (F5, F7, F9).

POST /api/detect/          image -> counts, detections, annotated image
POST /api/detect-video/    video -> per-class max count across sampled frames
GET  /api/history/         past inspections
GET  /api/history/<id>/    one inspection in full
GET  /api/health/          model info
"""

import logging

from django.core.files.base import ContentFile
from django.db import transaction
from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework.views import exception_handler as drf_exception_handler

from detector.models import Inspection
from detector.serializers import InspectionDetailSerializer, InspectionListSerializer
from detector.services.drawing import draw_detections, encode_jpeg
from detector.services.inference import get_detector
from detector.services.video import analyze_video
from detector.validators import UploadError, load_image, open_video

logger = logging.getLogger(__name__)

NO_FURNITURE_MSG = "No furniture detected. Try a brighter photo that shows more of the room."


def exception_handler(exc, context):
    """Every API error looks like {"error": "..."}."""
    response = drf_exception_handler(exc, context)
    if response is not None:
        detail = response.data.get("detail") if isinstance(response.data, dict) else None
        response.data = {"error": str(detail) if detail else str(response.data)}
    return response


def _error(message: str, code: int = status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"error": message}, status=code)


def _detail_payload(inspection: Inspection, request, **extra) -> dict:
    data = InspectionDetailSerializer(inspection, context={"request": request}).data
    payload = {
        "id": data["id"],
        "image_url": data["image_url"],
        "annotated_url": data["annotated_url"],
        "counts": data["counts"],
        "detections": data["detections"],
        "inference_ms": data["inference_ms"],
        "model": data["model_name"],
    }
    payload.update(extra)
    if not data["counts"]:
        payload["message"] = NO_FURNITURE_MSG
    return payload


class DetectView(APIView):
    def post(self, request):
        try:
            image, raw, ext = load_image(request.FILES.get("image"))
        except UploadError as exc:
            return _error(str(exc))

        detector = get_detector()
        result = detector.detect(image)
        annotated = draw_detections(image, result.detections)

        with transaction.atomic():
            inspection = Inspection(
                source=Inspection.Source.IMAGE,
                original_name=request.FILES["image"].name[:255],
                counts=result.counts,
                detections=[d.to_dict() for d in result.detections],
                inference_ms=result.inference_ms,
                model_name=detector.model_name,
            )
            inspection.image.save(f"upload{ext}", ContentFile(raw), save=False)
            inspection.annotated.save("result.jpg", ContentFile(encode_jpeg(annotated)), save=False)
            inspection.save()

        return Response(_detail_payload(inspection, request), status=status.HTTP_201_CREATED)


class DetectVideoView(APIView):
    def post(self, request):
        from django.conf import settings

        upload = request.FILES.get("video")
        try:
            with open_video(upload) as info:
                detector = get_detector()
                vr = analyze_video(info.path, info.fps, detector, settings.VIDEO_SAMPLE_FPS)
        except UploadError as exc:
            return _error(str(exc))

        if vr.best_frame is None:
            return _error("Could not read any frames from the video.")

        best = vr.best_frame
        annotated = draw_detections(vr.best_frame_image, best.result.detections)
        with transaction.atomic():
            inspection = Inspection(
                source=Inspection.Source.VIDEO,
                original_name=upload.name[:255],
                counts=vr.max_counts,
                detections=[d.to_dict() for d in best.result.detections],
                frames=[{"second": f.second, "counts": f.counts} for f in vr.frames],
                best_frame_second=best.second,
                inference_ms=vr.inference_ms,
                model_name=detector.model_name,
            )
            inspection.image.save("frame.jpg", ContentFile(encode_jpeg(vr.best_frame_image)), save=False)
            inspection.annotated.save("result.jpg", ContentFile(encode_jpeg(annotated)), save=False)
            inspection.save()

        return Response(
            _detail_payload(
                inspection,
                request,
                frames_analyzed=len(vr.frames),
                best_frame_second=best.second,
                frames=inspection.frames,
            ),
            status=status.HTTP_201_CREATED,
        )


class HistoryListView(generics.ListAPIView):
    queryset = Inspection.objects.all()
    serializer_class = InspectionListSerializer


class HistoryDetailView(generics.RetrieveAPIView):
    queryset = Inspection.objects.all()
    serializer_class = InspectionDetailSerializer


class HealthView(APIView):
    def get(self, request):
        return Response({"status": "ok", **get_detector().info()})
