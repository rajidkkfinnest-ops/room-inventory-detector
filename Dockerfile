FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DJANGO_DEBUG=0 DJANGO_ALLOWED_HOSTS=* YOLO_CONFIG_DIR=/tmp/Ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Bake the baseline weights into the image so the container starts offline.
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" \
    && python manage.py collectstatic --noinput -v0

EXPOSE 8000
# 1 worker: the model is loaded once per worker process. Use threads for concurrency.
CMD ["sh", "-c", "python manage.py migrate --noinput && gunicorn config.wsgi:application --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 4 --timeout 120"]
