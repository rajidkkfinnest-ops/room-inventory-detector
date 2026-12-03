import logging
import os
import sys

from django.apps import AppConfig
from django.conf import settings

logger = logging.getLogger(__name__)

# Management commands that never need the model.
_SKIP_PRELOAD = {"migrate", "makemigrations", "collectstatic", "shell", "createsuperuser", "check", "test"}


class DetectorConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "detector"

    def ready(self):
        if not settings.DETECTOR_PRELOAD:
            return
        if len(sys.argv) > 1 and sys.argv[1] in _SKIP_PRELOAD:
            return
        # With runserver's autoreloader, only load in the child that serves requests.
        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return
        from detector.services.inference import get_detector

        try:
            get_detector()
        except Exception:  # don't block startup; the first request will retry and report
            logger.exception("Failed to preload detector")
