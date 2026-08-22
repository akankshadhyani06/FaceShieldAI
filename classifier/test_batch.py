"""
test_batch.py
--------------
Run this after dropping a few sample images into:
    demo_data/real/
    demo_data/manipulated/

It runs predict() on every image and prints a simple accuracy summary,
so you can sanity-check the model + tune thresholds before handing off
to Member 4 / Member 5.

Usage:
    python test_batch.py
"""

import os
from inference import predict

DEMO_DIR = os.path.join(os.path.dirname(__file__), "demo_data")


def run_folder(folder_path, expected_label):
    correct = 0
    total = 0
    for fname in sorted(os.listdir(folder_path)):
        fpath = os.path.join(folder_path, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            result = predict(fpath)
        except Exception as e:
            print(f"  [SKIP] {fname}: {e}")
            continue

        total += 1
        got = "manipulated" if result["prediction"] in ("manipulated", "suspicious") else "authentic"
        is_correct = (got == expected_label)
        correct += is_correct
        flag = "OK " if is_correct else "MISS"
        print(f"  [{flag}] {fname:30s} -> {result}")

    return correct, total


def main():
    print("Testing demo_data/real/ (expected: authentic)")
    real_correct, real_total = run_folder(os.path.join(DEMO_DIR, "real"), "authentic")

    print("\nTesting demo_data/manipulated/ (expected: manipulated)")
    fake_correct, fake_total = run_folder(os.path.join(DEMO_DIR, "manipulated"), "manipulated")

    total = real_total + fake_total
    correct = real_correct + fake_correct
    if total == 0:
        print("\nNo images found. Add some .jpg/.png files to demo_data/real/ and demo_data/manipulated/ first.")
        return

    print(f"\nOverall: {correct}/{total} correct ({100 * correct / total:.1f}%)")


if __name__ == "__main__":
    main()
