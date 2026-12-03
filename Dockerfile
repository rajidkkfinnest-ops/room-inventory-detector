FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DJANGO_DEBUG=0 DJANGO_ALLOWED_HOSTS=* YOLO_CONFIG_DIR=/tmp/Ultralytics \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user (uid 1000 is also what Hugging Face Spaces uses).
RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app . .
USER app
# Bake the baseline weights into the image so the container starts offline.
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" \
    && python manage.py collectstatic --noinput -v0

EXPOSE 8000
# 1 worker: the model is loaded once per worker process. Threads give concurrency.
CMD ["sh", "-c", "python manage.py migrate --noinput && gunicorn config.wsgi:application --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120"]
