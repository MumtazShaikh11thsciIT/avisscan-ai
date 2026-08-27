"""Demo: run inference on synthetic images using the trained PyTorch model."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\HP\aviscan")

from aviscan.data.loading import preprocess_image
from aviscan.infer.api import load_inference_model

CKPT = Path(r"C:\Users\HP\aviscan\runs\synthetic_mvp_v1\best.pt")
DATA_DIR = Path(r"C:\Users\HP\aviscan\runs\synthetic_mvp_v1\data\images")

infer_model = load_inference_model(str(CKPT))
model = infer_model.model
model.eval()

with open(CKPT.with_suffix(".json")) as f:
    sidecar = json.load(f)
threshold = sidecar.get("threshold", 0.5)

demo_images = sorted(DATA_DIR.glob("*.png"))[:10]

print("=" * 60)
print("AviScan SYNTHETIC MVP Demo")
print("NOT clinical data. NOT clinical validation.")
print("=" * 60)

for img_path in demo_images:
    tensor = preprocess_image(str(img_path), size=64, to_tensor=True).unsqueeze(0)
    with torch.no_grad():
        logit = model(tensor).item()
    prob = 1.0 / (1.0 + np.exp(-logit))
    referral = int(prob >= threshold)
    print(f"  {img_path.name}: logit={logit:.4f}  prob={prob:.4f}  referral={referral}")

print("=" * 60)
print(f"Checkpoint: {CKPT}")
print(f"Threshold: {threshold}")
print("Demo complete.")
