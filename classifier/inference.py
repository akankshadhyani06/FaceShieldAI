"""
inference.py
-------------
Member 3's main deliverable.

Exposes a clean, framework-agnostic `predict()` function that:
  - Member 5 calls from FastAPI (`/analyze` route)
  - Member 4 calls (indirectly) when building Grad-CAM on top of this model
  - You can call directly from the command line for testing

No FastAPI / web code lives here on purpose, so it can be tested and
reused independently of the backend.
"""

from PIL import Image
import torch

from model import load_model

# ---- Thresholds (tune these after testing on real sample data) ----
REAL_THRESHOLD = 0.30        # score below this -> "authentic"
SUSPICIOUS_THRESHOLD = 0.60  # score below this -> "suspicious", above -> "manipulated"


def _load_image(image_input):
    """
    Accepts either a file path (str) or an already-opened PIL Image.
    Always returns an RGB PIL Image.
    """
    if isinstance(image_input, str):
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        raise ValueError(
            f"Unsupported image input type: {type(image_input)}. "
            "Expected a file path (str) or PIL.Image."
        )
    return img.convert("RGB")


def _score_to_verdict(fake_prob: float) -> dict:
    """Maps a raw fake-probability (0-1) to prediction + confidence bands."""
    if fake_prob < REAL_THRESHOLD:
        return {"prediction": "authentic", "confidence": "low"}
    elif fake_prob < SUSPICIOUS_THRESHOLD:
        return {"prediction": "suspicious", "confidence": "medium"}
    else:
        return {"prediction": "manipulated", "confidence": "high"}


def predict(image_input) -> dict:
    """
    Main entry point. Call this from Member 5's FastAPI route.

    Args:
        image_input: str file path OR PIL.Image
                      (this should be Member 2's `processed_face_path`
                       output — already cropped/aligned to a single face)

    Returns:
        dict matching the shared output contract, e.g.:
        {
            "prediction": "manipulated",   # authentic | suspicious | manipulated
            "manipulation_score": 0.92,    # 0.0 - 1.0, higher = more likely fake
            "confidence": "high"           # low | medium | high
        }
    """
    model, processor, device = load_model()

    image = _load_image(image_input)
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1).squeeze()

    # id2label from the model config tells us which index is "fake" vs "real"
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    fake_idx = next((i for i, label in id2label.items() if "fake" in label), 0)
    fake_prob = probs[fake_idx].item()

    result = _score_to_verdict(fake_prob)
    result["manipulation_score"] = round(fake_prob, 4)
    return result


def predict_from_member2_output(m2_output: dict) -> dict:
    """
    Convenience wrapper that consumes Member 2's raw JSON directly, e.g.:
        {
            "face_detected": true,
            "face_count": 1,
            "processed_face_path": "path/to/cropped_face.jpg",
            "bounding_box": [x, y, w, h]
        }

    Handles the "no face" / "multiple faces" edge cases so the pipeline
    doesn't crash on bad input.
    """
    if not m2_output.get("face_detected", False):
        return {"prediction": "no_face", "manipulation_score": None, "confidence": None}

    if m2_output.get("face_count", 1) > 1:
        return {"prediction": "multiple_faces", "manipulation_score": None, "confidence": None}

    return predict(m2_output["processed_face_path"])


if __name__ == "__main__":
    # Simple manual test:
    #   python inference.py path/to/some_face.jpg
    import sys

    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_image>")
        sys.exit(1)

    result = predict(sys.argv[1])
    print(result)
