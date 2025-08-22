FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# App
COPY app.py ./

# Default to best accuracy; point to mounted model paths at runtime
ENV WHISPER_MODEL_PRIMARY=/models/faster-whisper-large-v3 \
    WHISPER_MODEL_FALLBACK=/models/faster-whisper-small \
    DEVICE=cpu \
    COMPUTE_TYPE_GPU=float16 \
    COMPUTE_TYPE_CPU=int8

EXPOSE 8000
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
