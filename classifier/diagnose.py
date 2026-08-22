"""
diagnose.py
------------
Quick diagnostic: prints RAW probabilities for both classes
(Realism vs Deepfake) on a given image, so we can see exactly
what the model is outputting before any threshold logic touches it.

Usage:
    python3 diagnose.py demo_data/real/your_photo.jpg
"""

import sys
import torch
from model import load_model
from inference import _load_image

if len(sys.argv) < 2:
    print("Usage: python3 diagnose.py <path_to_image>")
    sys.exit(1)

model, processor, device = load_model()
image = _load_image(sys.argv[1])
inputs = processor(images=image, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1).squeeze()

id2label = model.config.id2label
print(f"\nImage: {sys.argv[1]}")
for idx, label in id2label.items():
    print(f"  {label:10s} (index {idx}): {probs[int(idx)].item():.4f}")

predicted_idx = torch.argmax(probs).item()
print(f"\nModel's raw top prediction: {id2label[predicted_idx]}")
