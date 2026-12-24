# VisionInspect AI — Production-Oriented FastAPI + ML Backend Image (CPU)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# Minimal runtime shared libraries for CPU OpenMP and headless OpenCV
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Non-root runtime user
RUN groupadd -r visioninspect \
    && useradd -r -g visioninspect -d /app -s /sbin/nologin visioninspect

# Install declared dependencies cleanly using PyTorch CPU wheel index
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy only runtime backend code, configuration contracts, and Alembic migrations
COPY --chown=visioninspect:visioninspect alembic.ini ./alembic.ini
COPY --chown=visioninspect:visioninspect alembic ./alembic
COPY --chown=visioninspect:visioninspect configs ./configs
COPY --chown=visioninspect:visioninspect src ./src

# Create mount target directories owned by non-root user
RUN mkdir -p /app/artifacts/models /app/artifacts/reports/unet /app/artifacts/inspections /app/.cache/torch/hub/checkpoints \
    && chown -R visioninspect:visioninspect /app/artifacts /app/.cache

USER visioninspect

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=4 \
    CMD ["python", "-c", "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3).status == 200 else 1)"]

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
