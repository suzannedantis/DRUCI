FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONPATH="/app:/app/LCS-Net"

WORKDIR /app

# System dependencies for OpenCV & PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY ml ./ml
COPY LCS-Net/dcp.py LCS-Net/model.py ./LCS-Net/
COPY LCS-Net/checkpoints/best.pt ./LCS-Net/checkpoints/best.pt
COPY LCS-Net/runs/detect/coral_unified_3class/weights/best.pt ./LCS-Net/runs/detect/coral_unified_3class/weights/best.pt
COPY static/samples ./static/samples

RUN mkdir -p static/results

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
