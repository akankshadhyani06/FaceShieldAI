"""
test_pipeline.py
Quick manual test harness for detector.py + preprocessing.py.

Run with:
    python test_pipeline.py

Drop real test photos into demo_data/real/ and demo_data/manipulated/
before running for meaningful face-detection results. This script also
generates a couple of synthetic images to prove the edge-case handling
(no face, blurry, unsupported format) works even with zero real photos.
"""

import os
import json
import numpy as np
import cv2

from preprocessing import process_image

DEMO_DIR = os.path.join(os.path.dirname(__file__), "..", "demo_data")


def make_synthetic_test_images():
    """Creates a few synthetic images to exercise edge cases without
    needing real face photos on hand."""
    os.makedirs(DEMO_DIR, exist_ok=True)

    # 1. Blank image -> should trigger "no face detected"
    blank = np.full((400, 400, 3), 200, dtype=np.uint8)
    blank_path = os.path.join(DEMO_DIR, "_test_no_face.jpg")
    cv2.imwrite(blank_path, blank)

    # 2. Heavily blurred noise image -> should trigger blur warning
    noise = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(noise, (51, 51), 30)
    blurred_path = os.path.join(DEMO_DIR, "_test_blurry.jpg")
    cv2.imwrite(blurred_path, blurred)

    # 3. Unsupported format -> rename a text file to .gif
    fake_path = os.path.join(DEMO_DIR, "_test_unsupported.gif")
    with open(fake_path, "wb") as f:
        f.write(b"not a real image")

    # 4. Nonexistent file path -> missing file error
    missing_path = os.path.join(DEMO_DIR, "_does_not_exist.jpg")

    return {
        "no_face": blank_path,
        "blurry": blurred_path,
        "unsupported_format": fake_path,
        "missing_file": missing_path,
    }


def run_on_folder(folder_path: str, label: str):
    if not os.path.isdir(folder_path):
        return
    files = [f for f in os.listdir(folder_path) if not f.startswith(".")]
    if not files:
        print(f"[{label}] (empty - drop test photos in {folder_path})")
        return
    for fname in files:
        path = os.path.join(folder_path, fname)
        print(f"\n[{label}] {fname}")
        try:
            result = process_image(path)
            print(json.dumps(result, indent=2))
        except Exception as e:
            print(f"  Unexpected exception: {e}")


def main():
    print("=" * 60)
    print("EDGE CASE TESTS (synthetic)")
    print("=" * 60)
    synthetic = make_synthetic_test_images()
    for label, path in synthetic.items():
        print(f"\n--- {label} ---")
        result = process_image(path)
        print(json.dumps(result, indent=2))

    print("\n" + "=" * 60)
    print("REAL IMAGE TESTS (demo_data/real, demo_data/manipulated)")
    print("=" * 60)
    run_on_folder(os.path.join(DEMO_DIR, "real"), "real")
    run_on_folder(os.path.join(DEMO_DIR, "manipulated"), "manipulated")


if __name__ == "__main__":
    main()
