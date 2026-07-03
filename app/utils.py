"""Image loading and prediction utilities."""

import io
import json
import os
import numpy as np
from PIL import Image

IMG_SIZE = (128, 128)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "image_classifier.keras")
CLASS_MAP_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "class_names.json")

_model = None
_class_names: list[str] = []


def _load_model():
    global _model, _class_names
    if _model is not None:
        return _model

    import tensorflow as tf  # deferred import — keeps startup fast when TF not needed

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. "
            "Run notebook/train_model.ipynb first to generate the model."
        )

    _model = tf.keras.models.load_model(MODEL_PATH)

    if os.path.exists(CLASS_MAP_PATH):
        with open(CLASS_MAP_PATH) as f:
            class_map = json.load(f)
        # class_map is {class_name: index} — invert to [name, name, ...]
        _class_names = [k for k, _ in sorted(class_map.items(), key=lambda x: x[1])]
    else:
        _class_names = [str(i) for i in range(_model.output_shape[-1])]

    return _model


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict(image_bytes: bytes) -> dict:
    model = _load_model()
    arr = preprocess_image(image_bytes)
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    label = _class_names[idx] if idx < len(_class_names) else str(idx)

    all_scores = {
        (_class_names[i] if i < len(_class_names) else str(i)): round(float(probs[i]) * 100, 2)
        for i in range(len(probs))
    }

    return {
        "predicted_class": label,
        "confidence": round(confidence * 100, 2),
        "all_scores": all_scores,
    }
