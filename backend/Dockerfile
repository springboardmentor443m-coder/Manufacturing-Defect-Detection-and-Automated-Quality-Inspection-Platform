# VisionInspect AI — backend (FastAPI + PyTorch CPU)
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/opt/torch

WORKDIR /app

# OpenCV-headless needs libglib; curl is used by the healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# requirements.txt pins the CPU-only torch build via the PyTorch CPU index (no 2.5 GB CUDA wheel)
RUN pip install -r requirements.txt

# Bake the ImageNet ResNet-18 weights into the image so containers never need internet at runtime
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)"

COPY app ./app
COPY scripts ./scripts

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/storage /app/models \
    && chown -R appuser:appuser /app /opt/torch
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

# One worker: inspection/training run in background threads and models are cached in memory per process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
