"""Server-rendered demo pages (F7, F8). The upload page talks to the JSON API."""

from django.core.paginator import Paginator
from django.shortcuts import get_object_or_404, render

from detector.classes import ROOM_CLASSES
from detector.models import Inspection


def index(request):
    return render(request, "detector/index.html", {"classes": ROOM_CLASSES})


def history(request):
    page = Paginator(Inspection.objects.all(), 20).get_page(request.GET.get("page"))
    return render(request, "detector/history.html", {"page": page})


def inspection_detail(request, pk):
    inspection = get_object_or_404(Inspection, pk=pk)
    return render(request, "detector/detail.html", {"inspection": inspection})
