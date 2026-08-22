"""
model.py
--------
Loads the pretrained deepfake-detection model (Member 3's part).

Uses a ViT (Vision Transformer) fine-tuned specifically for
real-vs-deepfake face classification, downloaded automatically
from Hugging Face the first time you run it (then cached locally).

Model card: https://huggingface.co/dima806/deepfake_vs_real_image_detection
(99.27% accuracy on a balanced real/fake face test set)
"""

import torch
from transformers import ViTForImageClassification, ViTImageProcessor

# You can swap this for any other compatible HF deepfake-detection checkpoint
MODEL_NAME = "dima806/deepfake_vs_real_image_detection"

_model = None
_processor = None


def load_model(device: str = None):
    """
    Loads (and caches) the model + image processor.
    Call this once at startup, not on every request.

    Returns:
        model (torch.nn.Module), processor, device (str)
    """
    global _model, _processor

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if _model is None or _processor is None:
        print(f"[model.py] Loading '{MODEL_NAME}' on {device} ...")
        _processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
        _model = ViTForImageClassification.from_pretrained(MODEL_NAME)
        _model.to(device)
        _model.eval()
        print("[model.py] Model loaded.")

    return _model, _processor, device


def get_last_conv_layer(model):
    """
    Helper for Member 4 (Grad-CAM / explainability).

    NOTE: This model is a Vision Transformer (ViT), not a CNN, so there is
    no traditional "last conv layer" — Grad-CAM needs to be adapted for
    ViT (e.g. using attention rollout or the last transformer block's
    output instead of a conv feature map).

    This function exposes the last transformer encoder layer so Member 4
    can attach hooks to it.
    """
    return model.vit.encoder.layer[-1]
