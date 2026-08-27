"""AviScan Web MVP — local browser demo with attention visualization."""
import json
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

LOG = r"C:\Users\HP\aviscan\web_mvp_loaded.txt"
with open(LOG, "w") as f:
    f.write(f"STEP 1: Before sys.path.insert\nFile: {__file__}\n")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

with open(LOG, "a") as f:
    f.write(f"STEP 2: Before numpy import\n")

import numpy as np

with open(LOG, "a") as f:
    f.write(f"STEP 2b: After numpy\n")

import base64

with open(LOG, "a") as f:
    f.write(f"STEP 2c: After base64\n")

import io

with open(LOG, "a") as f:
    f.write(f"STEP 2d: After io\n")

from PIL import Image

with open(LOG, "a") as f:
    f.write(f"STEP 2e: After PIL\n")

try:
    from aviscan.infer.api import load_inference_model
    with open(LOG, "a") as f:
        f.write(f"STEP 3: After all imports\n")
except Exception as e:
    with open(LOG, "a") as f:
        f.write(f"ERROR: {type(e).__name__}: {e}\n")
    raise

CKPT = Path(__file__).resolve().parents[1] / "runs" / "synthetic_mvp_v1" / "best.pt"
HOST = "127.0.0.1"
PORT = 8000

print(f"Loading checkpoint: {CKPT}")
infer_model = load_inference_model(str(CKPT))
print(f"Model loaded.")


def global_map_to_b64(attn_map, output_size=224):
    arr = attn_map[0, 0].detach().cpu().numpy()
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo > 1e-8:
        arr = (arr - lo) / (hi - lo)
    gray = Image.fromarray((arr * 255).astype(np.uint8)).resize(
        (output_size, output_size), resample=Image.BILINEAR)
    g = np.asarray(gray, dtype=np.float32) / 255.0
    rgb = np.zeros((output_size, output_size, 3), dtype=np.uint8)
    rgb[:, :, 0] = (np.clip(1.5 - 4 * np.abs(g - 0.75), 0, 1) * 255).astype(np.uint8)
    rgb[:, :, 1] = (np.clip(1.5 - 4 * np.abs(g - 0.5), 0, 1) * 255).astype(np.uint8)
    rgb[:, :, 2] = (np.clip(1.5 - 4 * np.abs(g - 0.25), 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def parse_multipart(content_type, body):
    parts = content_type.split("boundary=")
    if len(parts) < 2:
        raise ValueError("no boundary")
    boundary = parts[1].strip().encode()
    chunks = body.split(b"--" + boundary)
    for chunk in chunks:
        chunk = chunk.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        sep = chunk.find(b"\r\n\r\n")
        if sep == -1:
            continue
        headers = chunk[:sep].decode("utf-8", errors="replace")
        file_body = chunk[sep + 4:]
        if file_body.endswith(b"\r\n"):
            file_body = file_body[:-2]
        if 'filename="' in headers:
            return file_body
    return None


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AviScan — Diabetic Retinopathy Referral Screening</title>
<style>
  :root {
    --primary: #0066cc;
    --primary-dark: #004999;
    --refer: #dc3545;
    --no-refer: #28a745;
    --bg: #f4f6f9;
    --card-bg: #ffffff;
    --text: #212529;
    --text-light: #6c757d;
    --border: #dee2e6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
    display: flex; flex-direction: column; align-items: center; padding: 2rem 1rem;
  }
  .container { max-width: 680px; width: 100%; }
  header { text-align: center; margin-bottom: 2rem; }
  header h1 { font-size: 2rem; color: var(--primary); margin-bottom: 0.25rem; }
  header p { color: var(--text-light); font-size: 0.95rem; }
  .card {
    background: var(--card-bg); border-radius: 12px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08); padding: 2rem; margin-bottom: 1.5rem;
  }
  .upload-area {
    border: 2px dashed var(--border); border-radius: 8px; padding: 2rem;
    text-align: center; cursor: pointer; transition: border-color 0.2s, background 0.2s;
  }
  .upload-area:hover, .upload-area.dragover { border-color: var(--primary); background: #f0f7ff; }
  .upload-area input { display: none; }
  .upload-area label { cursor: pointer; display: block; }
  .upload-icon { font-size: 2.5rem; margin-bottom: 0.5rem; }
  .upload-text { color: var(--text-light); font-size: 0.9rem; }
  .preview-wrap { text-align: center; margin: 1rem 0; display: none; }
  .preview-wrap img {
    max-width: 100%; max-height: 320px; border-radius: 8px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.1); transition: transform 0.3s ease;
    transform-origin: center center; cursor: zoom-in;
  }
  .preview-wrap img.zoomed { cursor: zoom-out; }
  .zoom-hint { font-size: 0.78rem; color: var(--text-light); margin-top: 0.4rem; }
  .btn {
    display: block; width: 100%; padding: 0.85rem; font-size: 1rem;
    font-weight: 600; border: none; border-radius: 8px; cursor: pointer; transition: background 0.2s;
  }
  .btn-primary { background: var(--primary); color: #fff; margin-top: 1rem; }
  .btn-primary:hover { background: var(--primary-dark); }
  .btn-primary:disabled { background: #adb5bd; cursor: not-allowed; }
  .btn-secondary { background: #6c757d; color: #fff; margin-top: 1rem; }
  .btn-secondary:hover { background: #5a6268; }
  .spinner { display: none; text-align: center; padding: 1.5rem; color: var(--text-light); }
  .spinner .dot {
    display: inline-block; width: 10px; height: 10px; background: var(--primary);
    border-radius: 50%; animation: bounce 1.4s infinite ease-in-out both; margin: 0 2px;
  }
  .spinner .dot:nth-child(1) { animation-delay: -0.32s; }
  .spinner .dot:nth-child(2) { animation-delay: -0.16s; }
  @keyframes bounce {
    0%, 80%, 100% { transform: scale(0); } 40% { transform: scale(1); }
  }
  .result-card { display: none; text-align: center; }
  .result-badge {
    display: inline-block; padding: 0.6rem 2rem; border-radius: 50px;
    font-size: 1.3rem; font-weight: 700; color: #fff; margin: 1rem 0 0.5rem;
  }
  .result-badge.refer { background: var(--refer); }
  .result-badge.no-refer { background: var(--no-refer); }
  .result-explanation { font-size: 0.92rem; color: var(--text-light); margin-bottom: 1rem; }
  .prob-bar-wrap { background: #e9ecef; border-radius: 50px; height: 24px; margin: 1rem 0; overflow: hidden; }
  .prob-bar-fill { height: 100%; border-radius: 50px; background: var(--primary); transition: width 0.6s ease; }
  .prob-label { font-size: 0.85rem; color: var(--text-light); }
  .metrics { display: flex; justify-content: space-around; margin-top: 1.5rem; gap: 1rem; }
  .metric { text-align: center; flex: 1; }
  .metric-value { font-size: 1.1rem; font-weight: 700; }
  .metric-label { font-size: 0.75rem; color: var(--text-light); text-transform: uppercase; }
  .attention-section { margin-top: 1.5rem; border-top: 1px solid var(--border); padding-top: 1.5rem; display: none; }
  .attention-section h4 { margin-bottom: 0.5rem; font-size: 0.95rem; }
  .attention-section .subtitle { font-size: 0.78rem; color: var(--text-light); margin-bottom: 1rem; }
  .attention-row { display: flex; gap: 1rem; justify-content: center; flex-wrap: wrap; }
  .attention-item { text-align: center; flex: 1; min-width: 150px; }
  .attention-item img { width: 100%; max-width: 224px; border-radius: 6px; box-shadow: 0 1px 4px rgba(0,0,0,0.1); }
  .attention-item .caption { font-size: 0.75rem; color: var(--text-light); margin-top: 0.4rem; }
  .disclaimer {
    background: #fff3cd; border: 1px solid #ffc107; border-radius: 8px;
    padding: 1rem; font-size: 0.82rem; color: #856404; margin-top: 1.5rem; text-align: center;
  }
  .error { color: var(--refer); margin-top: 0.5rem; font-size: 0.85rem; display: none; }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>AviScan</h1>
    <p>Diabetic Retinopathy Referral Screening</p>
  </header>

  <div class="card">
    <div class="upload-area" id="uploadArea">
      <label for="fileInput">
        <div class="upload-icon">+</div>
        <div><strong>Click to upload</strong> or drag &amp; drop a retinal image</div>
        <div class="upload-text">PNG, JPG, JPEG &middot; Max 10 MB</div>
      </label>
      <input type="file" id="fileInput" accept="image/png,image/jpeg,image/jpg">
    </div>
    <div class="preview-wrap" id="previewWrap">
      <img id="previewImg" alt="Preview">
      <div class="zoom-hint" id="zoomHint">Click image to zoom</div>
    </div>
    <button class="btn btn-primary" id="analyzeBtn" disabled>Analyze Image</button>
    <div class="error" id="errorMsg"></div>
  </div>

  <div class="spinner" id="spinner">
    <span class="dot"></span><span class="dot"></span><span class="dot"></span>
    <p style="margin-top:0.75rem;">Analyzing image...</p>
  </div>

  <div class="card result-card" id="resultCard">
    <h3 style="margin-bottom:0.5rem;">Result</h3>
    <div class="result-badge" id="resultBadge">REFER</div>
    <div class="result-explanation" id="resultExplanation"></div>
    <div class="prob-label">Referral Probability</div>
    <div class="prob-bar-wrap"><div class="prob-bar-fill" id="probBar"></div></div>
    <div class="prob-label"><span id="probValue">0%</span></div>
    <div class="metrics">
      <div class="metric">
        <div class="metric-value" id="logitVal">—</div>
        <div class="metric-label">Logit</div>
      </div>
      <div class="metric">
        <div class="metric-value" id="threshVal">—</div>
        <div class="metric-label">Threshold</div>
      </div>
    </div>

    <div class="attention-section" id="attentionSection">
      <h4>AI Attention Visualization</h4>
      <div class="subtitle">Where the experimental model focused its analysis. This is NOT a confirmed lesion map.</div>
      <div class="attention-row">
        <div class="attention-item">
          <img id="attnOriginal" alt="Original">
          <div class="caption">Original Image</div>
        </div>
        <div class="attention-item">
          <img id="attnHeatmap" alt="Attention map">
          <div class="caption">Model Attention Heatmap</div>
        </div>
      </div>
    </div>

    <div class="disclaimer">
      <strong>Experimental use only.</strong> This MVP uses a synthetic-data-trained model.
      Results are NOT clinical validation. NOT for diagnosis or patient treatment.
    </div>

    <button class="btn btn-secondary" id="resetBtn">Analyze Another Image</button>
  </div>
</div>

<script>
const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const previewWrap = document.getElementById('previewWrap');
const previewImg = document.getElementById('previewImg');
const zoomHint = document.getElementById('zoomHint');
const analyzeBtn = document.getElementById('analyzeBtn');
const spinner = document.getElementById('spinner');
const resultCard = document.getElementById('resultCard');
const errorMsg = document.getElementById('errorMsg');
const resultBadge = document.getElementById('resultBadge');
const resultExplanation = document.getElementById('resultExplanation');
const probBar = document.getElementById('probBar');
const probValue = document.getElementById('probValue');
const logitVal = document.getElementById('logitVal');
const threshVal = document.getElementById('threshVal');
const resetBtn = document.getElementById('resetBtn');
const attnOriginal = document.getElementById('attnOriginal');
const attnHeatmap = document.getElementById('attnHeatmap');

let selectedFile = null;
let zoomed = false;

// Feature 2: Image zoom
previewImg.addEventListener('click', () => {
  zoomed = !zoomed;
  previewImg.style.transform = zoomed ? 'scale(2)' : 'scale(1)';
  previewImg.classList.toggle('zoomed', zoomed);
  zoomHint.textContent = zoomed ? 'Click to zoom out' : 'Click image to zoom';
});

// Drag & drop
uploadArea.addEventListener('dragover', e => { e.preventDefault(); uploadArea.classList.add('dragover'); });
uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
uploadArea.addEventListener('drop', e => {
  e.preventDefault(); uploadArea.classList.remove('dragover');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => {
  if (e.target.files.length) handleFile(e.target.files[0]);
});

function handleFile(file) {
  errorMsg.style.display = 'none';
  if (!file.type.match(/image\\/(png|jpeg|jpg)/)) {
    showError('Unsupported file type. Please upload a PNG or JPEG image.');
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError('File is too large. Maximum size is 10 MB.');
    return;
  }
  if (file.size === 0) { showError('The uploaded file is empty.'); return; }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    previewImg.style.transform = 'scale(1)';
    previewImg.classList.remove('zoomed');
    zoomed = false;
    previewWrap.style.display = 'block';
    analyzeBtn.disabled = false;
    previewImg.onload = () => {
      if (previewImg.naturalWidth < 32 || previewImg.naturalHeight < 32) {
        showError('Image is too small. Minimum dimension is 32x32 pixels.');
        selectedFile = null; analyzeBtn.disabled = true;
      }
    };
  };
  reader.readAsDataURL(file);
}

function showError(msg) { errorMsg.textContent = msg; errorMsg.style.display = 'block'; }

analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  analyzeBtn.disabled = true;
  resultCard.style.display = 'none';
  spinner.style.display = 'block';
  errorMsg.style.display = 'none';

  const formData = new FormData();
  formData.append('image', selectedFile);

  try {
    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json();
    if (data.error) { showError(data.error); return; }
    displayResult(data);
  } catch (err) {
    showError('Request failed: ' + err.message);
  } finally {
    spinner.style.display = 'none';
    analyzeBtn.disabled = false;
  }
});

function displayResult(d) {
  const pct = (d.probability * 100).toFixed(1);
  const isReferral = d.referral;

  resultBadge.textContent = isReferral ? 'REFER' : 'NO REFER';
  resultBadge.className = 'result-badge ' + (isReferral ? 'refer' : 'no-refer');
  resultExplanation.textContent = isReferral
    ? 'Referral recommended based on the experimental model output.'
    : 'No referral indicated based on the experimental model output.';

  probBar.style.width = pct + '%';
  probValue.textContent = pct + '%';
  logitVal.textContent = d.logit.toFixed(4);
  threshVal.textContent = d.threshold.toFixed(4);

  if (d.attention_map) {
    attnOriginal.src = previewImg.src;
    attnHeatmap.src = 'data:image/png;base64,' + d.attention_map;
    document.getElementById('attentionSection').style.display = 'block';
  }
  resultCard.style.display = 'block';
}

resetBtn.addEventListener('click', () => {
  selectedFile = null; fileInput.value = ''; previewImg.src = '';
  previewWrap.style.display = 'none'; resultCard.style.display = 'none';
  errorMsg.style.display = 'none'; analyzeBtn.disabled = true; zoomed = false;
});
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(PAGE.encode())

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404); return
        try:
            cl = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(cl)
            ct = self.headers.get("Content-Type", "")
            file_bytes = parse_multipart(ct, body)
            if file_bytes is None:
                self.send_error(400); return
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            try:
                result = infer_model.predict_image(tmp_path)
                attn = infer_model.attention_map(tmp_path)
                attn_b64 = global_map_to_b64(attn["global_map"])
                resp = {
                    "marker": "web_mvp_v1",
                    "logit": result["logit"],
                    "probability": result["probability"],
                    "referral": result["referral"],
                    "threshold": result["threshold"],
                    "attention_map": attn_b64,
                }
                data = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            finally:
                Path(tmp_path).unlink(missing_ok=True)
        except Exception as e:
            err = json.dumps({"error": str(e)}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)

server = HTTPServer((HOST, PORT), Handler)
print(f"AviScan Web MVP running at http://{HOST}:{PORT}")
server.serve_forever()
