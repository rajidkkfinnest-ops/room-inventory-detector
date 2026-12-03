from django.urls import path

from detector import views

urlpatterns = [
    path("", views.index, name="index"),
    path("history/", views.history, name="history"),
    path("history/<int:pk>/", views.inspection_detail, name="inspection-detail"),
]
