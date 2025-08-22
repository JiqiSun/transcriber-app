"""
Video/Audio Transcriber (Whisper via faster-whisper)
- Default Chinese transcription, optional English/Auto
- Quality toggle: Best (large-v3) vs Fast (small)
- Smart model/device fallback + debug logging

Requirements (pip):
  fastapi==0.112.2
  uvicorn[standard]==0.30.6
  python-multipart==0.0.9
  faster-whisper==1.0.3

Run locally:
  export DEVICE=cuda            # or cpu
  export WHISPER_MODEL_PRIMARY=large-v3
  export WHISPER_MODEL_FALLBACK=small
  export COMPUTE_TYPE_GPU=float16
  export COMPUTE_TYPE_CPU=int8
  uvicorn app:app --reload --host 0.0.0.0 --port 8000
"""

import os
import time
import json
import tempfile
import logging
import subprocess
from typing import Optional, Tuple

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, PlainTextResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ---------- Logging ----------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s :: %(message)s",
)
log = logging.getLogger("transcriber")

# ---------- Env & Globals ----------
MODEL_PRIMARY = os.getenv("WHISPER_MODEL_PRIMARY", "large-v3")   # best accuracy
MODEL_FALLBACK = os.getenv("WHISPER_MODEL_FALLBACK", "small")    # fast/compact
DEVICE_DEFAULT = os.getenv("DEVICE", "cuda")                     # cuda|cpu
COMPUTE_TYPE_GPU = os.getenv("COMPUTE_TYPE_GPU", "float16")      # best on GPU
COMPUTE_TYPE_CPU = os.getenv("COMPUTE_TYPE_CPU", "int8")         # decent on CPU

_model = None
_loaded_label = None
_loaded_device = None

def run_cmd(cmd: list) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except Exception as e:
        return 1, "", f"{e}"

def ffprobe_info(path: str) -> dict:
    code, out, err = run_cmd([
        "ffprobe","-v","error",
        "-show_entries","format=duration,format_name:stream=index,codec_type,codec_name",
        "-of","json", path
    ])
    if code == 0 and out:
        try:
            return json.loads(out)
        except Exception:
            log.debug("ffprobe JSON parse error", exc_info=True)
    else:
        log.warning("ffprobe failed: %s", err)
    return {}

def sizeof_fmt(num: int) -> str:
    for unit in ["B","KB","MB","GB","TB"]:
        if num < 1024.0:
            return f"{num:.1f}{unit}"
        num /= 1024.0
    return f"{num:.1f}PB"

# ---------- Model Loader with Smart Fallback ----------
def _load(model_ref: str, device: str):
    from faster_whisper import WhisperModel
    compute = COMPUTE_TYPE_GPU if device == "cuda" else COMPUTE_TYPE_CPU
    log.info("Loading model=%s on device=%s compute_type=%s", model_ref, device, compute)
    t0 = time.time()
    m = WhisperModel(model_ref, device=device, compute_type=compute)
    log.info("Model loaded in %.2fs", time.time() - t0)
    return m

def get_model(prefer_best: bool):
    """
    prefer_best=True -> try MODEL_PRIMARY first; else prefer MODEL_FALLBACK.
    Falls back across GPU->CPU and primary<->fallback combinations.
    """
    global _model, _loaded_label, _loaded_device

    if _model is not None and _loaded_label:
        # If loaded model matches user-selected tier, reuse it
        if prefer_best and "large" in _loaded_label:
            return _model
        if not prefer_best and "small" in _loaded_label:
            return _model
        # different tier requested → reload below

    tried = []
    order = []

    if prefer_best:
        # try large on GPU -> large on CPU -> small on GPU -> small on CPU
        order = [(MODEL_PRIMARY, DEVICE_DEFAULT),
                 (MODEL_PRIMARY, "cpu"),
                 (MODEL_FALLBACK, DEVICE_DEFAULT),
                 (MODEL_FALLBACK, "cpu")]
    else:
        # try small on GPU -> small on CPU -> large on GPU -> large on CPU
        order = [(MODEL_FALLBACK, DEVICE_DEFAULT),
                 (MODEL_FALLBACK, "cpu"),
                 (MODEL_PRIMARY, DEVICE_DEFAULT),
                 (MODEL_PRIMARY, "cpu")]

    for model_ref, device in order:
        try:
            m = _load(model_ref, device)
            _model = m
            _loaded_label = model_ref
            _loaded_device = device
            return _model
        except Exception as e:
            tried.append(f"{model_ref} on {device}: {e}")
            log.warning("Load failed for %s on %s: %s", model_ref, device, e)

    raise RuntimeError("Failed to load any model. Attempts:\n" + "\n".join(tried))

# ---------- FastAPI ----------
app = FastAPI(title="Video Transcriber", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

INDEX_HTML = """
<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>视频语音转文字 · Whisper</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei",Arial,sans-serif;margin:2rem}
.card{max-width:820px;margin:auto;padding:1.5rem;border:1px solid #eee;border-radius:16px;box-shadow:0 10px 30px rgba(0,0,0,.04)}
.row{margin:1rem 0}.btn{padding:.75rem 1.25rem;border-radius:12px;border:0;background:#000;color:#fff;cursor:pointer}
.muted{color:#666;font-size:.92rem}.radio{display:inline-flex;align-items:center;gap:.5rem;margin-right:1rem}
textarea{width:100%;min-height:280px;border-radius:12px;padding:1rem;border:1px solid #ddd;font-size:14px}
select,input[type="text"]{padding:.5rem .75rem;border-radius:10px;border:1px solid #ddd}
</style>
</head>
<body>
  <div class="card">
    <h1>视频语音转文字</h1>
    <p class="muted">默认中文转写；可选英文/自动检测。质量优先（large-v3）或速度优先（small）。</p>

    <form id="form" enctype="multipart/form-data">
      <div class="row">
        <input type="file" name="file" accept="video/*,audio/*" required />
      </div>

      <div class="row">
        <label class="radio"><input type="radio" name="lang" value="zh" checked> 中文（默认）</label>
        <label class="radio"><input type="radio" name="lang" value="en"> English</label>
        <label class="radio"><input type="radio" name="lang" value="auto"> 自动检测</label>
      </div>

      <div class="row">
        <label class="radio"><input type="radio" name="quality" value="best" checked> 质量优先（large-v3）</label>
        <label class="radio"><input type="radio" name="quality" value="fast"> 速度优先（small）</label>
      </div>

      <div class="row">
        <input type="text" name="hint" placeholder="可选：领域词/专有名词提示（initial prompt）"/>
      </div>

      <div class="row">
        <button class="btn" type="submit">开始转写</button>
      </div>
    </form>

    <div class="row">
      <textarea id="output" placeholder="转写结果将显示在这里…" readonly></textarea>
    </div>

    <div class="row">
      <details>
        <summary>健康检查 / Health</summary>
        <pre id="health"></pre>
      </details>
    </div>
  </div>

<script>
const form=document.getElementById('form');
const output=document.getElementById('output');
const health=document.getElementById('health');

async function refreshHealth(){
  try{ const r=await fetch('/health'); health.textContent=JSON.stringify(await r.json(),null,2);}
  catch(e){ health.textContent='health check failed: '+e;}
}
refreshHealth();

form.addEventListener('submit', async (e)=>{
  e.preventDefault();
  output.value="正在转写，请稍等…";
  const fd=new FormData(form);
  const r=await fetch('/transcribe',{method:'POST',body:fd});
  const txt=await r.text();
  output.value=txt;
  refreshHealth();
});
</script>
</body>
</html>
"""

@app.on_event("startup")
def startup_checks():
    code, out, err = run_cmd(["ffmpeg","-version"])
    if code == 0:
        log.info("FFmpeg OK: %s", (out.splitlines() or ["ffmpeg found"])[0])
    else:
        log.warning("FFmpeg not available: %s", err)
    log.info("Config: PRIMARY=%s FALLBACK=%s DEVICE_DEFAULT=%s GPU_TYPE=%s CPU_TYPE=%s",
             MODEL_PRIMARY, MODEL_FALLBACK, DEVICE_DEFAULT, COMPUTE_TYPE_GPU, COMPUTE_TYPE_CPU)

@app.get("/", response_class=HTMLResponse)
def index(): return INDEX_HTML

@app.get("/health", response_class=JSONResponse)
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "loaded_label": _loaded_label,
        "loaded_device": _loaded_device,
        "defaults": {
            "primary": MODEL_PRIMARY,
            "fallback": MODEL_FALLBACK,
            "device": DEVICE_DEFAULT
        }
    }

@app.post("/transcribe", response_class=PlainTextResponse)
async def transcribe(
    file: UploadFile = File(...),
    lang: str = Form("zh"),
    quality: str = Form("best"),            # best | fast
    hint: str = Form("", description="initial prompt")
):
    """
    Upload video/audio; returns plain text transcript.
    - lang: zh (default), en, auto
    - quality: best (large-v3) or fast (small)
    """
    t0 = time.time()

    # Save upload to temp file
    suffix = os.path.splitext(file.filename or "")[-1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        data = await file.read()
        tmp.write(data)
        tmp_path = tmp.name

    log.info("Upload: name=%s size=%s type=%s -> %s",
             file.filename, sizeof_fmt(len(data)), file.content_type, tmp_path)

    media = ffprobe_info(tmp_path)
    duration = media.get("format", {}).get("duration", "unknown")
    log.debug("ffprobe: %s", json.dumps(media, ensure_ascii=False))

    try:
        prefer_best = (quality == "best")
        model = get_model(prefer_best=prefer_best)

        # Language handling
        language = None if lang == "auto" else (lang if lang in ("zh","en") else "zh")

        # Accuracy-first defaults; slightly relaxed for fast mode
        settings = dict(
            language=language,
            vad_filter=True,
            condition_on_previous_text=True,
        )
        if prefer_best:
            settings.update(dict(
                beam_size=5,
                temperature=[0.0, 0.2, 0.4],
                initial_prompt=(hint or None),
            ))
        else:
            settings.update(dict(
                beam_size=1,
                temperature=0.0,
                initial_prompt=(hint or None),
            ))

        log.info("Transcribing (quality=%s, lang=%s)…", quality, language or "auto")
        t_tx = time.time()
        segments, info = model.transcribe(tmp_path, **settings)
        elapsed_tx = time.time() - t_tx
        log.info("Transcription done in %.2fs", elapsed_tx)

        lines = [s.text.strip() for s in segments if getattr(s, "text", "").strip()]
        text = "\n".join(lines) if lines else "(未识别到可转写的语音内容)"

        header = (
            f"[model: {_loaded_label} | device: {_loaded_device} | "
            f"quality: {quality} | lang: {getattr(info,'language',None) or language or 'auto'} | "
            f"media_duration(s): {duration} | total_time(s): {time.time()-t0:.2f}]"
        )
        return header + "\n\n" + text

    except Exception as e:
        log.exception("Transcription error")
        return PlainTextResponse("服务器错误：\n" + str(e), status_code=500)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
