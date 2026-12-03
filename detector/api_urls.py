from django.urls import path

from detector import api

urlpatterns = [
    path("detect/", api.DetectView.as_view(), name="api-detect"),
    path("detect-video/", api.DetectVideoView.as_view(), name="api-detect-video"),
    path("history/", api.HistoryListView.as_view(), name="api-history"),
    path("history/<int:pk>/", api.HistoryDetailView.as_view(), name="api-history-detail"),
    path("health/", api.HealthView.as_view(), name="api-health"),
]
