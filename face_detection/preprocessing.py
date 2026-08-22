"""
preprocessing.py
Member 2 - FaceLock Project

Responsibility:
    - Take a validated image + bounding box from detector.py
    - Crop the face region (with a small margin for context)
    - Resize to the model's expected input size
    - Normalize pixel values
    - Save the processed face to disk
    - Assemble the final output contract that Member 3 consumes:

        {
            "face_detected": true,
            "face_count": 1,
            "processed_face_path": "...",
            "bounding_box": [x, y, width, height]
        }
"""

import os
import uuid
from typing import Optional

import cv2
import numpy as np

from detector import (
    detect_faces,
    load_image_as_bgr,
    resize_if_too_large,
    BoundingBox,
    FaceDetectionError,
)

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

# Standard input size for most deepfake/face-swap classifiers
# (e.g. Xception-based FaceForensics++ models expect 299x299;
# many EfficientNet-based ones expect 224x224 - adjust to match
# whatever Member 3 finalizes).
MODEL_INPUT_SIZE = (224, 224)

# Extra padding around the detected face box, as a fraction of box size.
# Gives the model a bit of surrounding context (hairline, ears) which
# helps deepfake detectors pick up on blending-boundary artifacts.
CROP_MARGIN = 0.25

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "processed_faces")


# --------------------------------------------------------------------------
# Core steps
# --------------------------------------------------------------------------

def crop_face(image: np.ndarray, box: BoundingBox, margin: float = CROP_MARGIN) -> np.ndarray:
    """
    Crops the face region out of the full image, expanded by `margin` on
    each side, clamped to stay inside the image bounds.
    """
    h, w = image.shape[:2]

    pad_x = int(box.width * margin)
    pad_y = int(box.height * margin)

    x1 = max(0, box.x - pad_x)
    y1 = max(0, box.y - pad_y)
    x2 = min(w, box.x + box.width + pad_x)
    y2 = min(h, box.y + box.height + pad_y)

    return image[y1:y2, x1:x2]


def resize_face(face_image: np.ndarray, size=MODEL_INPUT_SIZE) -> np.ndarray:
    """Resizes the cropped face to the model's expected input dimensions."""
    return cv2.resize(face_image, size, interpolation=cv2.INTER_AREA)


def normalize_face(face_image: np.ndarray) -> np.ndarray:
    """
    Scales pixel values to [0, 1] float32. Most PyTorch pipelines apply
    mean/std normalization on top of this in Member 3's code (e.g.
    ImageNet mean/std) - this just handles the base [0,1] scaling so the
    saved array/preview is sane regardless of which model is used.
    """
    return face_image.astype(np.float32) / 255.0


def save_processed_face(face_image_bgr: np.ndarray, output_dir: str = PROCESSED_DIR) -> str:
    """
    Saves the (already resized) face as a JPEG to disk and returns the path.
    We save the un-normalized (0-255) version so it's viewable as a normal
    image file; normalization for the model happens at load-time in
    Member 3's inference code.
    """
    os.makedirs(output_dir, exist_ok=True)
    filename = f"face_{uuid.uuid4().hex[:10]}.jpg"
    out_path = os.path.join(output_dir, filename)
    cv2.imwrite(out_path, face_image_bgr)
    return out_path


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------

def process_image(image_path: str, output_dir: str = PROCESSED_DIR) -> dict:
    """
    Runs the full pipeline: validate -> detect -> crop -> resize -> save.
    Returns the output contract dict expected by Member 3, e.g.:

        {
            "face_detected": true,
            "face_count": 1,
            "processed_face_path": "face_detection/processed_faces/face_ab12cd34.jpg",
            "bounding_box": [x, y, width, height],
            "warnings": [...],
            "error": null
        }

    On hard failures (missing file, corrupt file, unsupported format) the
    contract still comes back with face_detected=False and an "error" field
    set, rather than raising - so Member 1's frontend / Member 5's API can
    always expect a clean JSON response.
    """
    try:
        detection = detect_faces(image_path)
    except FaceDetectionError as e:
        return {
            "face_detected": False,
            "face_count": 0,
            "processed_face_path": None,
            "bounding_box": None,
            "warnings": [],
            "error": str(e),
        }

    if not detection.face_detected:
        return {
            "face_detected": False,
            "face_count": 0,
            "processed_face_path": None,
            "bounding_box": None,
            "warnings": detection.warnings,
            "error": "No face detected in the uploaded image.",
        }

    # Re-load + resize the image the same way detect_faces did, so pixel
    # coordinates from the bounding box line up correctly.
    image_bgr = load_image_as_bgr(image_path)
    image_bgr = resize_if_too_large(image_bgr, warnings=[])

    box = detection.primary_bounding_box
    cropped = crop_face(image_bgr, box)

    if cropped.size == 0:
        return {
            "face_detected": False,
            "face_count": detection.face_count,
            "processed_face_path": None,
            "bounding_box": box.as_list(),
            "warnings": detection.warnings + ["Cropped face region was empty."],
            "error": "Face crop failed (empty region).",
        }

    resized = resize_face(cropped)
    processed_path = save_processed_face(resized, output_dir)

    return {
        "face_detected": True,
        "face_count": detection.face_count,
        "processed_face_path": processed_path,
        "bounding_box": box.as_list(),
        "is_blurry": detection.is_blurry,
        "blur_score": round(detection.blur_score, 2),
        "warnings": detection.warnings,
        "error": None,
    }


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <image_path>")
        sys.exit(1)

    result = process_image(sys.argv[1])
    print(json.dumps(result, indent=2))
