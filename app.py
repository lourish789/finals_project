"""
Catfish Fingerling Counter — Production API
===========================================
FastAPI backend deployed on Render.

Modes
-----
USE_ONNX=true  (default)  →  onnxruntime only, ~80-120 MB RAM  → Render free tier ✓
USE_ONNX=false            →  ultralytics + PyTorch, ~900 MB RAM → Render Starter+ only

Environment variables (see .env.example)
-----------------------------------------
USE_ONNX            true / false
MODEL_PATH          path to best.onnx or best.pt inside the container
MODEL_DOWNLOAD_URL  public download URL — model is fetched at startup if MODEL_PATH missing
CONF_THRESHOLD      detection confidence threshold (default 0.35)
IOU_THRESHOLD       NMS IOU threshold (default 0.45)
ALLOWED_ORIGINS     comma-separated CORS origins (default *)
PORT                set automatically by Render
"""

from __future__ import annotations

import base64
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── Path bootstrap ────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

# ── Global model state ────────────────────────────────────────────────────────

detector: Any = None                          # set in _boot_model()
CLASS_KEYS = ["fingerling", "post_fingerling", "juvenile"]

COLOR_MAP: Dict[str, tuple] = {
    "fingerling":      (0,   255,  0),
    "post_fingerling": (255, 191,  0),
    "juvenile":        (0,   140, 255),
    "unknown":         (160, 160, 160),
}


# ── Model bootstrap ───────────────────────────────────────────────────────────

def _maybe_download(path: str) -> None:
    """Download model from MODEL_DOWNLOAD_URL if the file is missing."""
    url = os.getenv("MODEL_DOWNLOAD_URL", "")
    if Path(path).exists() or not url:
        return

    log.info("Model not found locally — downloading from MODEL_DOWNLOAD_URL …")
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    import requests                            # already in requirements.txt
    try:
        resp = requests.get(url, stream=True, timeout=180)
        resp.raise_for_status()
        with open(path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=32_768):
                fh.write(chunk)
        log.info(f"✓ Model saved to {path} ({Path(path).stat().st_size // 1_048_576} MB)")
    except Exception as exc:
        log.error(f"Download failed: {exc}")


def _boot_model() -> None:
    global detector

    use_onnx     = os.getenv("USE_ONNX", "true").lower() == "true"
    model_path   = os.getenv("MODEL_PATH", "")
    conf         = float(os.getenv("CONF_THRESHOLD", "0.35"))
    iou          = float(os.getenv("IOU_THRESHOLD",  "0.45"))

    # ── ONNX path (free tier) ─────────────────────────────────────────────────
    if use_onnx:
        onnx_path = model_path or str(ROOT / "models" / "best.onnx")
        _maybe_download(onnx_path)

        try:
            from inference.onnx_detector import OnnxFingerlingDetector
            log.info(f"Loading ONNX model: {onnx_path}")
            detector = OnnxFingerlingDetector(
                model_path=onnx_path,
                confidence_threshold=conf,
                iou_threshold=iou,
            )
            log.info("✓ ONNX model ready")
            return
        except Exception as exc:
            log.warning(f"ONNX load failed ({exc}). Falling back to PyTorch …")

    # ── PyTorch / ultralytics path (paid tier) ────────────────────────────────
    pt_path = model_path or str(ROOT / "models" / "best.pt")
    _maybe_download(pt_path)

    try:
        from models.detector import FingerlingDetector
        log.info(f"Loading PyTorch model: {pt_path}")
        detector = FingerlingDetector(
            weights_path=pt_path if Path(pt_path).exists() else None,
            device="cpu",
            confidence_threshold=conf,
            iou_threshold=iou,
        )
        log.info("✓ PyTorch model ready")
    except Exception as exc:
        log.error(f"All model loaders failed: {exc}")
        detector = None


# ── FastAPI lifecycle ─────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("=== Fingerling Counter API starting up ===")
    _boot_model()
    yield
    log.info("=== Fingerling Counter API shutting down ===")


app = FastAPI(
    title="Catfish Fingerling Counter API",
    description=(
        "AI-powered REST API for counting and classifying catfish fingerlings. "
        "Supports single-image, batch, and URL-based detection."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS — restrict to your Vercel domain in production
_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _require_model() -> None:
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Check Render logs for startup errors.",
        )


def _empty_counts() -> Dict[str, int]:
    return {"total": 0, "fingerling": 0, "post_fingerling": 0, "juvenile": 0, "unknown": 0}


def _annotate(image: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """Draw bounding boxes + class labels onto a copy of the image."""
    out = image.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        color = COLOR_MAP.get(det.get("class_name", "unknown"), (128, 128, 128))

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label  = f"{det.get('class_display_name', 'Unknown')} {det.get('confidence', 0):.2f}"
        font   = cv2.FONT_HERSHEY_SIMPLEX
        fscale = 0.55
        (tw, th), _ = cv2.getTextSize(label, font, fscale, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4), font, fscale, (0, 0, 0), 1, cv2.LINE_AA)

    return out


def _run_detection(image: np.ndarray) -> Dict[str, Any]:
    """Core detection logic shared across all endpoints."""
    _require_model()

    detections = detector.detect(image)

    counts = _empty_counts()
    counts["total"] = len(detections)
    for det in detections:
        key = det.get("class_name", "unknown")
        counts[key] = counts.get(key, 0) + 1

    annotated = _annotate(image, detections)
    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(buf).decode()

    return {
        "counts": counts,
        "detections": [
            {
                "bbox":               d["bbox"],
                "class_name":         d.get("class_name", "unknown"),
                "class_display_name": d.get("class_display_name", "Unknown"),
                "confidence":         round(float(d.get("confidence", 0)), 3),
            }
            for d in detections
        ],
        "annotated_image": img_b64,       # base64-encoded JPEG
    }


def _decode_bytes(data: bytes, source_name: str = "upload") -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, f"Could not decode image from {source_name}. Upload JPEG/PNG.")
    return img


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "Catfish Fingerling Counter API",
        "version": "2.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    loaded = detector is not None
    return JSONResponse(
        status_code=200 if loaded else 503,
        content={
            "status":       "healthy" if loaded else "degraded — model not loaded",
            "model_loaded": loaded,
            "model_type":   type(detector).__name__ if loaded else None,
        },
    )


@app.get("/api/model/info", tags=["Model"])
async def model_info():
    """Returns class names and thresholds for the loaded model."""
    _require_model()
    return {
        "loaded":               True,
        "type":                 type(detector).__name__,
        "classes":              getattr(detector, "class_names", CLASS_KEYS),
        "confidence_threshold": getattr(detector, "confidence_threshold", None),
        "iou_threshold":        getattr(detector, "iou_threshold", None),
    }


@app.post("/api/detect/image", tags=["Detection"])
async def detect_single(file: UploadFile = File(...)):
    """
    Detect fingerlings in **one** uploaded image.

    Returns:
    - `counts`          — per-class and total counts
    - `detections`      — list of bounding boxes with class + confidence
    - `annotated_image` — base64 JPEG with boxes drawn
    """
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "File must be an image (image/jpeg, image/png, …)")

    data  = await file.read()
    image = _decode_bytes(data, file.filename or "upload")
    result = _run_detection(image)
    result["filename"] = file.filename
    return JSONResponse(result)


@app.post("/api/detect/batch", tags=["Detection"])
async def detect_batch(files: List[UploadFile] = File(...)):
    """
    Detect fingerlings in **multiple** uploaded images.

    Returns per-image results and aggregated `batch_totals`.
    """
    results      = []
    batch_totals = _empty_counts()

    for file in files:
        try:
            data  = await file.read()
            image = _decode_bytes(data, file.filename or "upload")
            result = _run_detection(image)
            result.update(filename=file.filename, status="success")
            results.append(result)
            for k in batch_totals:
                batch_totals[k] += result["counts"].get(k, 0)
        except HTTPException as exc:
            results.append({"filename": file.filename, "status": "error", "error": exc.detail})
        except Exception as exc:
            results.append({"filename": file.filename, "status": "error", "error": str(exc)})

    return JSONResponse(
        {
            "results":     results,
            "batch_totals": batch_totals,
            "total_files": len(files),
            "successful":  sum(1 for r in results if r.get("status") == "success"),
        }
    )


class URLRequest(BaseModel):
    url: str


@app.post("/api/detect/url", tags=["Detection"])
async def detect_from_url(req: URLRequest):
    """
    Detect fingerlings in an image fetched from a public URL.
    """
    import requests as _req
    try:
        resp = _req.get(req.url, timeout=20, stream=True)
        resp.raise_for_status()
        data = resp.content
    except Exception as exc:
        raise HTTPException(400, f"Failed to fetch URL: {exc}")

    image  = _decode_bytes(data, req.url)
    result = _run_detection(image)
    result["url"] = req.url
    return JSONResponse(result)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False, workers=1)
