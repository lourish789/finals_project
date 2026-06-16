# Catfish Fingerling Counter — Deployment Guide

> **Target stack**
> | Layer | Platform | Cost |
> |-------|----------|------|
> | Frontend (static HTML/JS) | Vercel | Free |
> | Backend / ML inference | Render | Free tier (ONNX) |

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Repository structure](#2-repository-structure)
3. [Prepare your model — export to ONNX](#3-prepare-your-model--export-to-onnx)
4. [Handle large model files](#4-handle-large-model-files)
5. [Deploy the backend to Render](#5-deploy-the-backend-to-render)
6. [Deploy the frontend to Vercel](#6-deploy-the-frontend-to-vercel)
7. [Wire frontend → backend (CORS + API URL)](#7-wire-frontend--backend-cors--api-url)
8. [Smoke-test the live deployment](#8-smoke-test-the-live-deployment)
9. [Environment variable reference](#9-environment-variable-reference)
10. [Upgrading to PyTorch mode (paid Render tier)](#10-upgrading-to-pytorch-mode-paid-render-tier)
11. [Troubleshooting](#11-troubleshooting)
12. [Cost & scaling notes](#12-cost--scaling-notes)

---

## 1. Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | Only needed locally for the ONNX export step |
| Git | any | Both repos pushed to GitHub / GitLab |
| ultralytics | 8.x | Local only — used once to export to ONNX |
| Render account | — | https://render.com (free) |
| Vercel account | — | https://vercel.com (free) |

> **Note on `model.pkl`**: YOLOv8 produces `.pt` (PyTorch) checkpoints, not `.pkl` files.  
> This guide uses `best.pt` → ONNX export. If your pipeline does produce a `.pkl`,  
> replace the export step with your own serialisation logic and adapt the detector class.

---

## 2. Repository structure

Organise your project into **two separate repositories** (or two sub-folders  
committed to one mono-repo). Vercel and Render each deploy from a root path  
you point them to.

```
catfish-fingerling-counter/           ← mono-repo root (or two separate repos)
│
├── backend/                          → deployed to Render
│   ├── app.py                        # FastAPI entry point
│   ├── src/
│   │   ├── inference/
│   │   │   ├── __init__.py
│   │   │   └── onnx_detector.py      # lightweight ONNX runtime detector
│   │   ├── models/                   # copy from your existing src/models/
│   │   │   ├── detector.py           # (used only in PyTorch mode)
│   │   │   ├── tracker.py
│   │   │   └── size_classifier.py
│   │   └── video/                    # copy from your existing src/video/
│   │       └── visualization.py
│   ├── models/
│   │   ├── best.onnx                 # ← your exported model (see Step 3)
│   │   └── README.md
│   ├── config/
│   │   └── config.yaml
│   ├── requirements.txt              # ONNX deps (free tier)
│   ├── requirements-torch.txt        # PyTorch deps (paid tier)
│   ├── render.yaml                   # Render Blueprint
│   ├── Procfile
│   └── .env.example
│
└── frontend/                         → deployed to Vercel
    ├── index.html
    └── vercel.json
```

**Copy your existing `src/` into `backend/src/`**:
```bash
cp -r src/models  backend/src/models
cp -r src/video   backend/src/video
```
The ONNX path in production does not require those modules, but having them  
there lets you switch to PyTorch mode without code changes.

---

## 3. Prepare your model — export to ONNX

Run this **once on your local machine** (requires ultralytics + PyTorch):

```python
# export_model.py  (run locally)
from ultralytics import YOLO

# Path to your best trained checkpoint
model = YOLO("runs/fingerling_detector/weights/best.pt")

# Export to ONNX — creates best.onnx in the same folder
model.export(
    format="onnx",
    imgsz=640,
    simplify=True,      # reduces model graph size
    opset=17,           # onnxruntime 1.19 supports opset 17
    half=False,         # CPU inference — keep float32
    dynamic=False,      # fixed batch size = 1
)
```

```bash
python export_model.py
# → runs/fingerling_detector/weights/best.onnx
```

Copy the resulting file into `backend/models/`:

```bash
cp runs/fingerling_detector/weights/best.onnx backend/models/best.onnx
```

**Verify the export** (optional but recommended):
```python
import onnxruntime as ort, numpy as np

sess = ort.InferenceSession("backend/models/best.onnx")
dummy = np.random.rand(1, 3, 640, 640).astype(np.float32)
out = sess.run(None, {sess.get_inputs()[0].name: dummy})
print("Output shape:", out[0].shape)   # should be (1, 7, 8400) for 3 classes
```

---

## 4. Handle large model files

| Model size | Strategy |
|-----------|----------|
| < 50 MB (e.g. YOLOv8n ONNX ≈ 12 MB) | Commit directly to git — simplest |
| 50 – 500 MB | Use **Git LFS** |
| > 500 MB | **Download at startup** from cloud storage |

### Option A — Git LFS (recommended for 12-100 MB models)

```bash
# Install (once per machine)
git lfs install

# Track .onnx files
git lfs track "*.onnx"
git add .gitattributes

# Add and commit the model normally
git add backend/models/best.onnx
git commit -m "add onnx model via git lfs"
git push
```

Render automatically downloads LFS files during build. No extra config needed.

### Option B — Cloud storage download at startup

1. Upload `best.onnx` to a cloud location that provides a **direct download URL**:
   - **AWS S3** — create a pre-signed URL or make the object public
   - **Google Drive** — `https://drive.google.com/uc?export=download&id=FILE_ID`
   - **Hugging Face Hub** — `huggingface_hub.hf_hub_download()` (add `huggingface_hub` to requirements.txt)
   - **Cloudflare R2** / any CDN with a direct link

2. In `render.yaml` (or Render dashboard), set:
   ```
   MODEL_DOWNLOAD_URL = https://your-bucket.s3.amazonaws.com/best.onnx
   MODEL_PATH         = models/best.onnx
   ```

3. The `app.py` already contains `_maybe_download()` which runs at startup:
   - If `MODEL_PATH` file is missing AND `MODEL_DOWNLOAD_URL` is set, it downloads the file.
   - Subsequent restarts skip the download (file cached on Render's ephemeral disk).
   - **Caveat**: Render free tier has ephemeral storage — the model is re-downloaded  
     after each deploy. Factor in ~15-30 s cold-start time for large files.

### Option C — Hugging Face Hub (clean, versioned)

```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli upload YOUR_USERNAME/fingerling-counter best.onnx
```

In `_boot_model()` add:
```python
from huggingface_hub import hf_hub_download
onnx_path = hf_hub_download(
    repo_id="YOUR_USERNAME/fingerling-counter",
    filename="best.onnx",
    cache_dir="/tmp/hf_cache"
)
```

---

## 5. Deploy the backend to Render

### 5a. Push backend code to GitHub

```bash
cd backend
git init
git add .
git commit -m "initial backend"
git remote add origin https://github.com/YOUR_USERNAME/fingerling-counter-api.git
git push -u origin main
```

### 5b. Create a Render Web Service

1. Go to https://dashboard.render.com → **New → Web Service**
2. Connect your GitHub account and select the `fingerling-counter-api` repo
3. Fill in:

   | Field | Value |
   |-------|-------|
   | **Name** | `fingerling-counter-api` |
   | **Root Directory** | *(leave blank if repo root is `backend/`)* |
   | **Runtime** | Python 3 |
   | **Build Command** | `pip install -r requirements.txt` |
   | **Start Command** | `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1` |
   | **Plan** | Free |

4. Under **Advanced**, add these **Environment Variables**:

   | Key | Value |
   |-----|-------|
   | `USE_ONNX` | `true` |
   | `MODEL_PATH` | `models/best.onnx` |
   | `MODEL_DOWNLOAD_URL` | *(your cloud URL, or leave blank if using git)* |
   | `CONF_THRESHOLD` | `0.35` |
   | `IOU_THRESHOLD` | `0.45` |
   | `ALLOWED_ORIGINS` | `*` *(tighten to Vercel URL after deploy)* |
   | `PYTHON_VERSION` | `3.11.9` |
   | `PYTHONUNBUFFERED` | `1` |

5. Click **Create Web Service**. Render will build and deploy automatically.

### 5b (alternative) — Blueprint deploy

If you've pushed `render.yaml` to the repo root:

```
Render Dashboard → New → Blueprint → select your repo
```

Render reads `render.yaml` and creates the service automatically.

### 5c. Confirm it's running

After the build finishes (3-5 min on first deploy), your service URL will be:

```
https://fingerling-counter-api.onrender.com
```

Test it:
```bash
curl https://fingerling-counter-api.onrender.com/health
# → {"status":"healthy","model_loaded":true,"model_type":"OnnxFingerlingDetector"}

curl https://fingerling-counter-api.onrender.com/docs
# → Swagger UI in browser
```

---

## 6. Deploy the frontend to Vercel

### 6a. Push frontend code to GitHub

```bash
cd frontend
git init
git add .
git commit -m "initial frontend"
git remote add origin https://github.com/YOUR_USERNAME/fingerling-counter-ui.git
git push -u origin main
```

### 6b. Import project in Vercel

1. Go to https://vercel.com/new → **Import Git Repository**
2. Select `fingerling-counter-ui`
3. Configure:

   | Field | Value |
   |-------|-------|
   | **Framework Preset** | Other |
   | **Root Directory** | `.` |
   | **Build Command** | *(leave blank — static HTML, no build step)* |
   | **Output Directory** | `.` |

4. Click **Deploy**

After ~30 seconds your frontend will be live at:

```
https://fingerling-counter-ui.vercel.app
```

---

## 7. Wire frontend → backend (CORS + API URL)

### 7a. Update ALLOWED_ORIGINS on Render

In **Render Dashboard → fingerling-counter-api → Environment**:

```
ALLOWED_ORIGINS = https://fingerling-counter-ui.vercel.app
```

Click **Save**. Render restarts the service automatically.

### 7b. Set the API URL in the frontend

The frontend has a settings bar at the top. After opening the Vercel URL:

1. Paste your Render URL into the **API URL** field:
   ```
   https://fingerling-counter-api.onrender.com
   ```
2. Click **Connect**
3. The status pill turns green: **Model ready** ✓

The URL is saved to `localStorage`, so users only need to set it once.

> **Optional hardcode**: If you prefer the frontend to connect to a fixed backend  
> without a settings bar, find the `getApiUrl()` function in `index.html` and  
> return a hardcoded string:
> ```js
> function getApiUrl() {
>   return 'https://fingerling-counter-api.onrender.com';
> }
> ```
> Then redeploy to Vercel.

---

## 8. Smoke-test the live deployment

### Via the UI
1. Open `https://fingerling-counter-ui.vercel.app`
2. Set API URL → Connect → status pill shows green
3. Upload a test fingerling image → annotated result appears with counts

### Via curl / httpie
```bash
# Single image detection
curl -X POST https://fingerling-counter-api.onrender.com/api/detect/image \
  -F "file=@/path/to/test.jpg" \
  | python3 -m json.tool

# Batch
curl -X POST https://fingerling-counter-api.onrender.com/api/detect/batch \
  -F "files=@/path/to/img1.jpg" \
  -F "files=@/path/to/img2.jpg" \
  | python3 -m json.tool

# From URL
curl -X POST https://fingerling-counter-api.onrender.com/api/detect/url \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/catfish.jpg"}' \
  | python3 -m json.tool
```

### Interactive API docs (Swagger)
```
https://fingerling-counter-api.onrender.com/docs
```

---

## 9. Environment variable reference

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_ONNX` | `true` | `true` = ONNX Runtime (free tier). `false` = PyTorch (paid tier). |
| `MODEL_PATH` | `models/best.onnx` | Relative path to the model file inside the container. |
| `MODEL_DOWNLOAD_URL` | *(empty)* | Direct download URL for the model. Downloaded at startup if `MODEL_PATH` is missing. |
| `CONF_THRESHOLD` | `0.35` | Minimum detection confidence score (0–1). |
| `IOU_THRESHOLD` | `0.45` | NMS overlap threshold (0–1). |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins. Use your Vercel URL in production. |
| `PORT` | set by Render | HTTP port. Render sets this automatically — do not override. |
| `PYTHON_VERSION` | `3.11.9` | Python runtime version on Render. |
| `PYTHONUNBUFFERED` | `1` | Ensures `print()` and `log` lines appear in real time in Render logs. |

---

## 10. Upgrading to PyTorch mode (paid Render tier)

If you need the full ultralytics pipeline (tracking, video, etc.) and can afford  
Render Starter ($7/month, dedicated 512 MB RAM):

1. Switch the build command in Render:
   ```
   pip install -r requirements-torch.txt
   ```
2. Set `USE_ONNX=false` in environment variables.
3. Set `MODEL_PATH=models/best.pt`.
4. Upload `best.pt` via Git LFS or `MODEL_DOWNLOAD_URL`.
5. Upgrade Render plan to **Starter** or higher.

> **RAM budget**: PyTorch CPU + ultralytics ≈ 900 MB–1.2 GB at runtime.  
> The Render free tier (512 MB) will OOM. Starter (512 MB) is borderline —  
> Individual (2 GB, $25/mo) is comfortable.

---

## 11. Troubleshooting

### Backend

| Symptom | Cause | Fix |
|---------|-------|-----|
| Build fails: `ERROR: No matching distribution for onnxruntime` | Wrong Python version | Set `PYTHON_VERSION=3.11.9` in env vars |
| `/health` returns `model_loaded: false` | Model file not found at startup | Check `MODEL_PATH`, add `MODEL_DOWNLOAD_URL`, check Render logs |
| `OOMKilled` on startup | PyTorch loaded on free tier | Switch to ONNX mode (`USE_ONNX=true`) |
| Cold start takes 30-60 s | Render free tier spins down after 15 min idle | Expected. First request after inactivity is slow. Consider a keep-alive ping (UptimeRobot free tier). |
| CORS error in browser | `ALLOWED_ORIGINS` not set to Vercel URL | Update env var, redeploy |
| Detection returns all zeros | Model loaded from pretrained COCO, not your custom weights | Ensure `MODEL_PATH` points to your trained `best.onnx` |
| Output shape mismatch in ONNX detector | Model exported with different `imgsz` | Re-export with `imgsz=640` or update `input_size` in `OnnxFingerlingDetector` |

### Frontend

| Symptom | Cause | Fix |
|---------|-------|-----|
| Status pill stays grey | Wrong API URL or backend still building | Wait for Render build, check URL |
| "Unreachable" even after deploy | Free tier instance spinning up | Wait 30-60 s and retry — first request wakes the instance |
| Images upload but annotated result is blank | CORS not configured | Set `ALLOWED_ORIGINS` on Render to your Vercel domain |
| `detail: "Model is not loaded"` | Model failed to load at startup | Check Render deploy logs for errors |

### Local testing (before deploying)

```bash
# Backend
cd backend
pip install -r requirements.txt
cp .env.example .env          # edit MODEL_PATH etc.
uvicorn app:app --reload --port 8000

# Frontend
# Just open frontend/index.html in a browser
# Set API URL to http://localhost:8000
```

---

## 12. Cost & scaling notes

### Free tier limits

| Resource | Render Free | Notes |
|----------|------------|-------|
| RAM | 512 MB shared | Enough for ONNX (≈ 120 MB). Tight for PyTorch (≈ 900 MB). |
| CPU | 0.1 vCPU shared | Inference latency ≈ 200-800 ms/image on YOLOv8n |
| Instance hours | 750 h/month | Enough for one always-on service |
| Sleep after idle | 15 min | First request after idle takes 30-60 s to wake |
| Build minutes | 500/month | Each deploy uses ~2-3 min |

### Keeping the service warm (optional)

Use [UptimeRobot](https://uptimerobot.com) (free) to ping `/health` every 14 minutes.  
This prevents the instance sleeping on Render free tier.

```
Monitor type: HTTP(S)
URL:          https://fingerling-counter-api.onrender.com/health
Interval:     14 minutes
```

### Scaling path

| Need | Upgrade |
|------|---------|
| No cold starts, consistent response | Render Starter ($7/mo) |
| PyTorch + video processing | Render Individual ($25/mo, 2 GB RAM) |
| GPU inference | Render GPU instance or Modal.com |
| High traffic | Add multiple Render instances + load balancer |
| Serverless | Package as Lambda/Cloud Run with ONNX Runtime |
