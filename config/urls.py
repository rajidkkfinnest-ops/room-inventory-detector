from django.conf import settings
from django.contrib import admin
from django.urls import include, path, re_path
from django.views.static import serve

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", include("detector.api_urls")),
    path("", include("detector.urls")),
]

if not settings.USE_S3:
    # Local-storage mode (dev, Docker, HF Spaces): Django serves uploaded/annotated images itself.
    urlpatterns += [
        re_path(r"^media/(?P<path>.*)$", serve, {"document_root": settings.MEDIA_ROOT}),
    ]
