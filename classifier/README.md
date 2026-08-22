# classifier/ — Member 3: Deepfake Detection Model

This folder is your (Member 3's) part of the FaceShieldAI pipeline.
It takes a single cropped face image and returns a real-vs-manipulated
prediction with a confidence score.

## Setup

```bash
cd classifier
pip install -r requirements.txt
```

First run will download the pretrained model automatically from
Hugging Face (~350MB, one-time, then cached).

## Files

| File | Purpose |
|---|---|
| `model.py` | Loads the pretrained ViT deepfake-detection model (once) |
| `inference.py` | Main `predict()` function — the one everyone else calls |
| `test_batch.py` | Runs predictions on `demo_data/` and prints accuracy |
| `demo_data/real/` | Put a few real face photos here for testing |
| `demo_data/manipulated/` | Put a few known deepfake/manipulated faces here for testing |

## Quick test

```bash
# Single image
python inference.py demo_data/real/sample1.jpg

# Batch test (after adding images to demo_data/)
python test_batch.py
```

## How to use this in code (for Member 5)

```python
from classifier.inference import predict

result = predict("path/to/cropped_face.jpg")
# {"prediction": "manipulated", "manipulation_score": 0.92, "confidence": "high"}
```

If you're plugging in Member 2's raw JSON output directly:

```python
from classifier.inference import predict_from_member2_output

m2_output = {
    "face_detected": True,
    "face_count": 1,
    "processed_face_path": "path/to/cropped_face.jpg",
    "bounding_box": [10, 20, 100, 100]
}
result = predict_from_member2_output(m2_output)
```

## Output contract

```json
{
  "prediction": "manipulated",       // authentic | suspicious | manipulated | no_face | multiple_faces
  "manipulation_score": 0.92,        // 0.0 - 1.0, null if no_face/multiple_faces
  "confidence": "high"               // low | medium | high, null if no_face/multiple_faces
}
```

## For Member 4 (Grad-CAM / explainability)

**Decision: staying with the ViT model.** It's the safest, most reliable
option for a hackathon deadline — swapping to a CNN either meant fragile,
undocumented weights or much lower deepfake-specific accuracy. Member 4
needs a ViT-compatible explainability method instead of vanilla Grad-CAM.

Import the model directly, not just the final score:

```python
from classifier.model import load_model, get_last_conv_layer

model, processor, device = load_model()
target_layer = get_last_conv_layer(model)  # last transformer encoder block
```

**Recommended approach — use `pytorch-grad-cam`'s built-in ViT support.**
This library already ships a `reshape_transform` specifically for Vision
Transformers, so Member 4 doesn't need to implement attention rollout by hand:

```python
pip install grad-cam

import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from classifier.model import load_model, get_last_conv_layer

model, processor, device = load_model()
target_layer = [get_last_conv_layer(model)]

def reshape_transform(tensor, height=14, width=14):
    # ViT outputs [batch, num_patches + 1, hidden_dim] — drop the
    # classification token (index 0) and reshape patches back into a
    # spatial grid so Grad-CAM math can be applied.
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)  # -> [batch, channels, H, W]
    return result

cam = GradCAM(model=model, target_layers=target_layer, reshape_transform=reshape_transform)
```

`height` and `width` = 14 for this model, since input is 224x224 with
16x16 patches (224 / 16 = 14).

**Fallback if that library gives trouble:** attention rollout — average
the attention weights across all heads/layers and trace how much each
patch contributes to the final classification token. More manual to
implement, but has no dependency on Grad-CAM's gradient assumptions at all.

## TODO before demo day

- [ ] Add 10-20 real + 10-20 manipulated sample images to `demo_data/`
      and run `test_batch.py` to check accuracy and tune thresholds
      in `inference.py` (`REAL_THRESHOLD`, `SUSPICIOUS_THRESHOLD`)
- [ ] Confirm input format with Member 2 (file path vs in-memory array,
      RGB vs BGR, whether their crop is already the right aspect ratio)
- [ ] Share this folder's `predict()` signature with Member 4 and Member 5
      once it's stable
- [ ] Send Member 4 the "For Member 4" section above so they set up
      `pytorch-grad-cam` with the ViT `reshape_transform` from day one
