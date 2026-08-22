"""
detector.py
Member 2 - FaceLock Project

Responsibility:
    - Validate uploaded images
    - Detect faces (MediaPipe primary, OpenCV Haar Cascade fallback)
    - Handle edge cases: no face / multiple faces / blurry / unsupported
      format / corrupt file / extremely large image
    - Return a clean, JSON-serializable result dict

This module does NOT crop/resize/normalize the face - that's preprocessing.py.
It only detects and reports bounding boxes + status flags.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

SUPPORTED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "BMP"}

# Anything above this on the longest side gets downscaled before detection
# (protects against extremely large images blowing up memory/time).
MAX_DIMENSION = 3000

# Below this variance of Laplacian, we consider the image "blurry".
# This is a heuristic threshold - tune based on real test images.
BLUR_THRESHOLD = 100.0

# MediaPipe detection confidence
MIN_DETECTION_CONFIDENCE = 0.5


class FaceDetectionError(Exception):
    """Raised for hard failures (bad file, unreadable, etc.)."""
    pass


@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    def as_list(self) -> List[int]:
        return [self.x, self.y, self.width, self.height]


@dataclass
class DetectionResult:
    face_detected: bool
    face_count: int
    bounding_boxes: List[BoundingBox] = field(default_factory=list)
    primary_bounding_box: Optional[BoundingBox] = None
    is_blurry: bool = False
    blur_score: float = 0.0
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    image_shape: Optional[tuple] = None  # (h, w, channels) after any resize

    def to_dict(self) -> dict:
        return {
            "face_detected": self.face_detected,
            "face_count": self.face_count,
            "bounding_box": self.primary_bounding_box.as_list()
            if self.primary_bounding_box
            else None,
            "all_bounding_boxes": [b.as_list() for b in self.bounding_boxes],
            "is_blurry": self.is_blurry,
            "blur_score": round(self.blur_score, 2),
            "warnings": self.warnings,
            "error": self.error,
        }


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def validate_image(image_path: str) -> Image.Image:
    """
    Validates that the file exists, is readable, and is a supported format.
    Returns a PIL Image on success, raises FaceDetectionError otherwise.
    """
    if not os.path.exists(image_path):
        raise FaceDetectionError(f"File not found: {image_path}")

    try:
        img = Image.open(image_path)
        img.verify()  # checks integrity without fully decoding
    except (UnidentifiedImageError, OSError) as e:
        raise FaceDetectionError(f"Unreadable or corrupt image file: {e}")

    # verify() closes the file handle internally on some Pillow versions -
    # reopen for actual use.
    img = Image.open(image_path)

    fmt = (img.format or "").upper()
    if fmt not in SUPPORTED_FORMATS:
        raise FaceDetectionError(
            f"Unsupported image format '{fmt}'. Supported: {sorted(SUPPORTED_FORMATS)}"
        )

    return img


def load_image_as_bgr(image_path: str) -> np.ndarray:
    """
    Loads an image as an OpenCV BGR array, converting from any PIL-readable
    format (including palette/RGBA) and correcting EXIF orientation.
    """
    pil_img = validate_image(image_path)

    # Correct EXIF rotation (common with phone camera uploads)
    try:
        from PIL import ImageOps
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception:
        pass

    pil_img = pil_img.convert("RGB")
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr


def resize_if_too_large(image: np.ndarray, warnings: List[str]) -> np.ndarray:
    """
    Downscales an image if its longest side exceeds MAX_DIMENSION.
    Keeps aspect ratio. Mutates `warnings` in place.
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest > MAX_DIMENSION:
        scale = MAX_DIMENSION / float(longest)
        new_w, new_h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        warnings.append(
            f"Image was extremely large ({w}x{h}); downscaled to {new_w}x{new_h}."
        )
    return image


def compute_blur_score(image: np.ndarray) -> float:
    """
    Variance of the Laplacian - a common, cheap blur heuristic.
    Lower values => blurrier image.

    Cast to a native Python float: cv2/numpy return numpy.float64, which
    happens to subclass Python's float so it's JSON-safe on its own, but
    keeping this explicit avoids relying on that implementation detail.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------------------------------
# Detection backends
# --------------------------------------------------------------------------

def _detect_with_mediapipe(image_bgr: np.ndarray) -> List[BoundingBox]:
    """
    Uses MediaPipe's legacy `solutions.face_detection` API when available.

    NOTE: Recent mediapipe releases (0.10.2x+) dropped the bundled
    `solutions` module in favor of the newer Tasks API, which requires
    downloading a .tflite model file at runtime. If `mp.solutions` isn't
    present (or the Tasks model can't be fetched, e.g. no network), this
    returns an empty list and the caller falls back to OpenCV Haar
    Cascade automatically - so the pipeline still works either way.

    If you want the legacy API specifically, pin an older version locally:
        pip install "mediapipe==0.10.9"
    """
    if not hasattr(mp, "solutions"):
        return []

    h, w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    mp_face_detection = mp.solutions.face_detection
    boxes: List[BoundingBox] = []

    with mp_face_detection.FaceDetection(
        model_selection=1,  # 1 = full-range model, better for varied distances
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    ) as detector:
        results = detector.process(image_rgb)

        if results.detections:
            for det in results.detections:
                rel_box = det.location_data.relative_bounding_box
                x = int(rel_box.xmin * w)
                y = int(rel_box.ymin * h)
                bw = int(rel_box.width * w)
                bh = int(rel_box.height * h)

                # Clamp to image bounds (MediaPipe can return slightly
                # out-of-frame boxes near edges)
                x = max(0, x)
                y = max(0, y)
                bw = min(bw, w - x)
                bh = min(bh, h - y)

                if bw > 0 and bh > 0:
                    boxes.append(BoundingBox(x, y, bw, bh))

    return boxes


def _detect_with_opencv_fallback(image_bgr: np.ndarray) -> List[BoundingBox]:
    """
    Haar Cascade fallback in case MediaPipe finds nothing - useful for
    profile faces / unusual lighting MediaPipe sometimes misses, and keeps
    the pipeline from being a single point of failure.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    detections = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )

    return [BoundingBox(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detections]


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def detect_faces(image_path: str) -> DetectionResult:
    """
    Full detection pipeline for a single image path.
    Never raises for expected edge cases (no face, blurry, etc.) - those
    are reported in the returned DetectionResult. Only raises
    FaceDetectionError for hard failures (missing file, unreadable,
    unsupported format).
    """
    warnings: List[str] = []

    image_bgr = load_image_as_bgr(image_path)
    image_bgr = resize_if_too_large(image_bgr, warnings)

    blur_score = compute_blur_score(image_bgr)
    # bool(...) matters here: numpy.float64 < float returns numpy.bool_,
    # not a native Python bool, which json.dumps() cannot serialize.
    # (In NumPy 2.x that type even prints its class name as "bool",
    # which makes the resulting TypeError very easy to misread.)
    is_blurry = bool(blur_score < BLUR_THRESHOLD)
    if is_blurry:
        warnings.append(
            f"Image appears blurry (sharpness score {blur_score:.1f}, "
            f"threshold {BLUR_THRESHOLD})."
        )

    boxes = _detect_with_mediapipe(image_bgr)
    if not boxes:
        boxes = _detect_with_opencv_fallback(image_bgr)
        if boxes:
            warnings.append("Face found via fallback detector (MediaPipe found none).")

    face_count = len(boxes)
    face_detected = face_count > 0

    primary_box = None
    if face_detected:
        # If multiple faces, treat the LARGEST bounding box as the primary
        # subject (most likely the profile-picture subject rather than a
        # background face).
        primary_box = max(boxes, key=lambda b: b.width * b.height)
        if face_count > 1:
            warnings.append(
                f"{face_count} faces detected; using the largest face as primary."
            )

    return DetectionResult(
        face_detected=face_detected,
        face_count=face_count,
        bounding_boxes=boxes,
        primary_bounding_box=primary_box,
        is_blurry=is_blurry,
        blur_score=blur_score,
        warnings=warnings,
        image_shape=image_bgr.shape,
    )


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python detector.py <image_path>")
        sys.exit(1)

    path = sys.argv[1]
    try:
        result = detect_faces(path)
        print(json.dumps(result.to_dict(), indent=2))
    except FaceDetectionError as e:
        print(json.dumps({"error": str(e)}, indent=2))