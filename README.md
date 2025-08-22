# Video/Audio Transcriber (Whisper · faster-whisper)

A minimal web app (FastAPI) to transcribe uploaded **video/audio** into text.  
- Default transcription language: **Chinese** (可选 English / Auto).  
- **Quality toggle**: Best (`large-v3`) vs Fast (`small`).  
- Smart fallbacks across GPU→CPU and primary→fallback models.  
- Deployed locally or via Docker.  

This README covers **Local Development** and **Docker Deployment**, including how to **pre-download models** so users never wait on first run.

---

## Project Structure

```
transcriber-app/
├─ app.py
├─ requirements.txt
├─ Dockerfile
├─ docker-compose.yml        (optional)
└─ models/                   (optional; only if you pre-download)
   ├─ faster-whisper-large-v3/
   └─ faster-whisper-small/
```

---

## Requirements

- **Python** 3.10 or 3.11  
- **ffmpeg** installed on the host (for media decoding)  
  - macOS: `brew install ffmpeg`  
  - Ubuntu/Debian: `sudo apt-get install ffmpeg`  
  - Windows (choco): `choco install ffmpeg`  

---

## 1) Local Development

### 1.1 Create and activate a virtualenv
```bash
python -m venv venv
# macOS/Linux
source venv/bin/activate
# Windows PowerShell
# venv\Scripts\Activate.ps1
```

### 1.2 Install dependencies
```bash
pip install -r requirements.txt
```

### 1.3 Environment variables (defaults included)
You can run with no env set. For best accuracy on a GPU host:

```bash
# Accuracy-first defaults
export WHISPER_MODEL_PRIMARY=large-v3
export WHISPER_MODEL_FALLBACK=small
export DEVICE=cuda                  # or cpu
export COMPUTE_TYPE_GPU=float16
export COMPUTE_TYPE_CPU=int8
export LOG_LEVEL=INFO               # or DEBUG
```

> CPU-only machines: set `DEVICE=cpu`. Large-v3 on CPU is slower but works (int8).

### 1.4 (Optional but recommended) Pre-download models
This avoids any first-run download delays. Pick one:

**A) huggingface-cli**
```bash
pip install -U huggingface_hub
huggingface-cli download Systran/faster-whisper-large-v3 \
  --local-dir ./models/faster-whisper-large-v3 --local-dir-use-symlinks False
huggingface-cli download guillaumekln/faster-whisper-small \
  --local-dir ./models/faster-whisper-small --local-dir-use-symlinks False

export WHISPER_MODEL_PRIMARY="$PWD/models/faster-whisper-large-v3"
export WHISPER_MODEL_FALLBACK="$PWD/models/faster-whisper-small"
```

**B) git-lfs**
```bash
git lfs install
git clone https://huggingface.co/Systran/faster-whisper-large-v3
git clone https://huggingface.co/guillaumekln/faster-whisper-small
mkdir -p models && mv faster-whisper-* models/

export WHISPER_MODEL_PRIMARY="$PWD/models/faster-whisper-large-v3"
export WHISPER_MODEL_FALLBACK="$PWD/models/faster-whisper-small"
```

### 1.5 Run the app
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

---

## 2) Docker Deployment

Two recommended patterns:

### Option A — Pre-download models on the host, then **mount** into the container
Small image; instant boot.

1) Pre-download models (see Local Dev §1.4) so you have:
```
./models/faster-whisper-large-v3
./models/faster-whisper-small
```

2) Build the image:
```bash
docker build -t transcriber:latest .
```

3) Run (CPU):
```bash
docker run --rm -p 8000:8000 \
  -v "$PWD/models/faster-whisper-large-v3":/models/faster-whisper-large-v3 \
  -v "$PWD/models/faster-whisper-small":/models/faster-whisper-small \
  -e WHISPER_MODEL_PRIMARY=/models/faster-whisper-large-v3 \
  -e WHISPER_MODEL_FALLBACK=/models/faster-whisper-small \
  -e DEVICE=cpu \
  -e COMPUTE_TYPE_CPU=int8 \
  transcriber:latest
```

3b) Run (GPU, best accuracy):  
Requires **NVIDIA Container Toolkit** on the host.
```bash
docker run --rm -p 8000:8000 --gpus all \
  -v "$PWD/models/faster-whisper-large-v3":/models/faster-whisper-large-v3 \
  -v "$PWD/models/faster-whisper-small":/models/faster-whisper-small \
  -e WHISPER_MODEL_PRIMARY=/models/faster-whisper-large-v3 \
  -e WHISPER_MODEL_FALLBACK=/models/faster-whisper-small \
  -e DEVICE=cuda \
  -e COMPUTE_TYPE_GPU=float16 \
  transcriber:latest
```

### Option B — **Bake** models into the image
Zero external deps at runtime; larger image.

1) Pre-download models (as above).

2) Ensure your `Dockerfile` copies them:
```dockerfile
# excerpt
COPY models/faster-whisper-large-v3 /models/faster-whisper-large-v3
COPY models/faster-whisper-small   /models/faster-whisper-small
ENV WHISPER_MODEL_PRIMARY=/models/faster-whisper-large-v3 \
    WHISPER_MODEL_FALLBACK=/models/faster-whisper-small
```

3) Build & run:
```bash
docker build -t transcriber:models .
docker run --rm -p 8000:8000 -e DEVICE=cpu -e COMPUTE_TYPE_CPU=int8 transcriber:models
# GPU:
# docker run --rm -p 8000:8000 --gpus all -e DEVICE=cuda -e COMPUTE_TYPE_GPU=float16 transcriber:models
```

### (Optional) docker-compose
```yaml
services:
  transcriber:
    build: .
    image: transcriber:latest
    ports:
      - "8000:8000"
    environment:
      WHISPER_MODEL_PRIMARY: /models/faster-whisper-large-v3
      WHISPER_MODEL_FALLBACK: /models/faster-whisper-small
      DEVICE: "cpu"           # set to "cuda" on GPU host
      COMPUTE_TYPE_GPU: "float16"
      COMPUTE_TYPE_CPU: "int8"
    volumes:
      - ./models/faster-whisper-large-v3:/models/faster-whisper-large-v3
      - ./models/faster-whisper-small:/models/faster-whisper-small
    # For GPU with Compose v3.8+:
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - capabilities: ["gpu"]
```
Run:
```bash
docker compose up --build
```

---

## 3) Application Usage

- UI: open `http://localhost:8000`, upload a video/audio file.  
- Language: 中文（默认）/ English / 自动检测。  
- Quality: 质量优先（large-v3） or 速度优先（small）。  
- Optional “hint” field to bias decoding with domain terms (initial prompt).  

### API endpoints

- `GET /` — HTML upload form  
- `POST /transcribe` — multipart form fields:  
  - `file` (required): audio/video  
  - `lang` (optional): `zh` | `en` | `auto` (default `zh`)  
  - `quality` (optional): `best` | `fast` (default `best`)  
  - `hint` (optional): initial prompt/domain terms  
- `GET /health` — JSON status  

**Example (curl):**
```bash
curl -F "file=@sample.mp4" -F "lang=zh" -F "quality=best" http://localhost:8000/transcribe
```

---

## 4) Configuration Reference (env vars)

| Variable                 | Purpose                                       | Default     |
|--------------------------|-----------------------------------------------|-------------|
| `WHISPER_MODEL_PRIMARY`  | Primary model name or local folder path       | `large-v3`  |
| `WHISPER_MODEL_FALLBACK` | Fallback model name or local folder path      | `small`     |
| `DEVICE`                 | `cuda` or `cpu`                               | `cuda`      |
| `COMPUTE_TYPE_GPU`       | Compute type on GPU                           | `float16`   |
| `COMPUTE_TYPE_CPU`       | Compute type on CPU                           | `int8`      |
| `LOG_LEVEL`              | `DEBUG`/`INFO`/`WARNING`/`ERROR`              | `INFO`      |

> You can pass **model folder paths** (e.g., `/models/faster-whisper-large-v3`) instead of model names to run fully offline.

---

## 5) Troubleshooting

- **Stuck at `huggingface.co:443`** (first run): pre-download models (see §1.4) and point env to the local folders.  
- **`LocalEntryNotFoundError`**: cache empty/corrupt and no internet. Pre-download or copy models from another machine. Use `--local-dir-use-symlinks False`.  
- **ffmpeg not found**: install ffmpeg on the host or ensure it’s installed in the container (Dockerfile includes it).  
- **GPU not detected**: verify NVIDIA drivers + Container Toolkit; try `docker run --gpus all nvidia/cuda:12.1.0-base nvidia-smi`.  
- **Slow CPU performance**: use `quality=fast` or deploy on a GPU host.  
- **Large files**: start with short clips to confirm setup; consider fronting with Nginx for big uploads later.  

---

## 6) .dockerignore (recommended)

```
venv/
__pycache__/
*.pyc
.git
# If you bake models into the image, keep them out of context size:
# models/
```

---

## 7) Security & Production Notes

- Add auth (basic token or reverse proxy) if exposing publicly.  
- Consider request size limits and timeouts (Nginx/Traefik in front).  
- For long videos or high concurrency, prefer GPU with `large-v3` and keep models local.  
- Enable structured logging (`LOG_LEVEL=INFO/DEBUG`) and external monitoring as needed.  

---

## License

This template uses `faster-whisper` (CTranslate2). Check upstream licenses and model terms before commercial deployment.
