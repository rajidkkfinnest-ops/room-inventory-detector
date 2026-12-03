from django.contrib import admin

from detector.models import Inspection


@admin.register(Inspection)
class InspectionAdmin(admin.ModelAdmin):
    list_display = ("id", "source", "original_name", "total_items", "inference_ms", "model_name", "created_at")
    list_filter = ("source", "model_name")
    readonly_fields = ("counts", "detections", "frames", "created_at")
