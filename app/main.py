"""FastAPI application — CNN Image Classifier."""

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import os

from utils import predict

app = FastAPI(title="CNN Image Classifier", version="1.0.0")

# ── Static files (CSS / JS if needed) ─────────────────────────────────────────
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ── HTML front-end ─────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>CNN Image Classifier</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 2rem;
      color: #e0e0e0;
    }
    .card {
      background: rgba(255,255,255,0.05);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 20px;
      padding: 2.5rem;
      width: 100%;
      max-width: 520px;
      box-shadow: 0 24px 48px rgba(0,0,0,0.4);
    }
    h1 { font-size: 1.6rem; font-weight: 700; margin-bottom: 0.4rem; color: #fff; }
    .subtitle { font-size: 0.9rem; color: #94a3b8; margin-bottom: 2rem; }

    .drop-zone {
      border: 2px dashed rgba(99,102,241,0.6);
      border-radius: 14px;
      padding: 2rem;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s;
      position: relative;
    }
    .drop-zone:hover, .drop-zone.dragover {
      border-color: #6366f1;
      background: rgba(99,102,241,0.08);
    }
    .drop-zone input { position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; height: 100%; }
    .drop-icon { font-size: 2.8rem; margin-bottom: 0.5rem; }
    .drop-text { font-size: 0.9rem; color: #94a3b8; }
    .drop-text strong { color: #6366f1; }

    #preview-wrap { margin: 1.2rem 0; display: none; text-align: center; }
    #preview { max-height: 220px; max-width: 100%; border-radius: 10px; border: 1px solid rgba(255,255,255,0.1); }

    .btn {
      width: 100%;
      padding: 0.85rem;
      border: none;
      border-radius: 10px;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      background: linear-gradient(135deg, #6366f1, #8b5cf6);
      color: #fff;
      transition: opacity 0.2s, transform 0.1s;
    }
    .btn:hover { opacity: 0.9; }
    .btn:active { transform: scale(0.98); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }

    #result {
      margin-top: 1.5rem;
      padding: 1.2rem 1.4rem;
      border-radius: 12px;
      background: rgba(255,255,255,0.05);
      border: 1px solid rgba(255,255,255,0.08);
      display: none;
    }
    .result-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: .06em; color: #94a3b8; }
    .result-class { font-size: 1.5rem; font-weight: 700; color: #a5b4fc; margin: 0.2rem 0 0.8rem; }
    .confidence-bar-wrap { background: rgba(255,255,255,0.08); border-radius: 99px; overflow: hidden; height: 10px; }
    .confidence-bar { height: 100%; background: linear-gradient(90deg,#6366f1,#8b5cf6); border-radius: 99px; transition: width 0.6s ease; }
    .confidence-pct { font-size: 0.85rem; color: #c4b5fd; margin-top: 0.35rem; }

    .scores { margin-top: 1rem; }
    .scores-title { font-size: 0.75rem; text-transform: uppercase; letter-spacing: .06em; color: #94a3b8; margin-bottom: 0.5rem; }
    .score-row { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.45rem; font-size: 0.85rem; }
    .score-name { width: 80px; flex-shrink: 0; color: #e2e8f0; }
    .score-bg { flex: 1; background: rgba(255,255,255,0.08); border-radius: 99px; height: 7px; }
    .score-fill { height: 100%; border-radius: 99px; background: #475569; }
    .score-pct { width: 44px; text-align: right; color: #94a3b8; }

    .error-box {
      margin-top: 1.2rem;
      padding: 0.9rem 1.1rem;
      background: rgba(239,68,68,0.12);
      border: 1px solid rgba(239,68,68,0.3);
      border-radius: 10px;
      font-size: 0.9rem;
      color: #fca5a5;
      display: none;
    }
    #spinner { display: none; text-align: center; margin: 0.8rem 0; font-size: 0.9rem; color: #94a3b8; }
  </style>
</head>
<body>
<div class="card">
  <h1>🔍 CNN Image Classifier</h1>
  <p class="subtitle">Upload an image to classify it using a trained convolutional neural network.</p>

  <div class="drop-zone" id="dropZone">
    <input type="file" id="fileInput" accept="image/*"/>
    <div class="drop-icon">🖼️</div>
    <div class="drop-text">Drag & drop or <strong>click to upload</strong></div>
    <div class="drop-text" style="margin-top:0.3rem;font-size:0.8rem">JPG / PNG / WEBP</div>
  </div>

  <div id="preview-wrap"><img id="preview" alt="Preview"/></div>

  <div id="spinner">⏳ Classifying...</div>
  <button class="btn" id="predictBtn" disabled onclick="runPrediction()">Classify Image</button>

  <div id="result">
    <div class="result-label">Predicted Class</div>
    <div class="result-class" id="resultClass">—</div>
    <div class="confidence-bar-wrap">
      <div class="confidence-bar" id="confBar" style="width:0%"></div>
    </div>
    <div class="confidence-pct" id="confText">—</div>
    <div class="scores" id="scoresDiv"></div>
  </div>
  <div class="error-box" id="errorBox"></div>
</div>

<script>
  const fileInput  = document.getElementById('fileInput');
  const dropZone   = document.getElementById('dropZone');
  const previewWrap= document.getElementById('preview-wrap');
  const preview    = document.getElementById('preview');
  const predictBtn = document.getElementById('predictBtn');
  const resultDiv  = document.getElementById('result');
  const errorBox   = document.getElementById('errorBox');
  const spinner    = document.getElementById('spinner');
  let selectedFile = null;

  fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));
  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault(); dropZone.classList.remove('dragover');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });

  function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) return;
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = e => { preview.src = e.target.result; previewWrap.style.display = 'block'; };
    reader.readAsDataURL(file);
    predictBtn.disabled = false;
    resultDiv.style.display = 'none';
    errorBox.style.display = 'none';
  }

  async function runPrediction() {
    if (!selectedFile) return;
    predictBtn.disabled = true;
    spinner.style.display = 'block';
    resultDiv.style.display = 'none';
    errorBox.style.display = 'none';

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const res = await fetch('/predict', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Prediction failed');
      showResult(data);
    } catch (err) {
      errorBox.textContent = '❌ ' + err.message;
      errorBox.style.display = 'block';
    } finally {
      spinner.style.display = 'none';
      predictBtn.disabled = false;
    }
  }

  function showResult(data) {
    document.getElementById('resultClass').textContent = data.predicted_class.toUpperCase();
    document.getElementById('confBar').style.width = data.confidence + '%';
    document.getElementById('confText').textContent = `Confidence: ${data.confidence}%`;

    const scoresDiv = document.getElementById('scoresDiv');
    const entries = Object.entries(data.all_scores).sort((a, b) => b[1] - a[1]);
    scoresDiv.innerHTML = '<div class="scores-title">All Class Scores</div>' +
      entries.map(([cls, pct]) =>
        `<div class="score-row">
          <span class="score-name">${cls}</span>
          <div class="score-bg"><div class="score-fill" style="width:${pct}%;${cls===data.predicted_class?'background:#6366f1':''}"></div></div>
          <span class="score-pct">${pct}%</span>
        </div>`
      ).join('');
    resultDiv.style.display = 'block';
  }
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    allowed = {"image/jpeg", "image/png", "image/webp", "image/gif"}
    if file.content_type not in allowed:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload JPG, PNG, or WEBP.")

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")

    try:
        result = predict(contents)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    return JSONResponse(content=result)


@app.get("/health")
async def health():
    return {"status": "ok"}
