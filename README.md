# models/

Place your trained model weights here:

  best.onnx   ← recommended for Render free tier
  best.pt     ← only for Render Starter+ (USE_ONNX=false)

## Export your .pt model to ONNX

Run this once on your local machine (requires ultralytics + torch):

```python
from ultralytics import YOLO

model = YOLO("runs/fingerling_detector/weights/best.pt")
model.export(format="onnx", imgsz=640, simplify=True)
# → creates runs/fingerling_detector/weights/best.onnx
```

Then copy best.onnx into this folder.

## Large model files (> 100 MB)

If your .onnx is large, do NOT commit it directly:
  1. Use Git LFS:       git lfs track "*.onnx"  &&  git lfs install
  2. Or upload to cloud storage and set MODEL_DOWNLOAD_URL in render.yaml.

YOLOv8n ONNX is ~12 MB — safe to commit directly.
YOLOv8s ONNX is ~28 MB — borderline (Git LFS recommended).
YOLOv8m+ ONNX          — use Git LFS or cloud storage.
