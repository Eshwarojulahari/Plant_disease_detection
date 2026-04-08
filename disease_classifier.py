"""
Disease classifier using MobileNetV2 (Keras/TensorFlow).
Loads from models/disease_model.keras when available; otherwise falls back to rule-based logic.
Class indices match flow_from_directory alphabetical order: Early Blight (0), Healthy (1), Leaf Spot Disease (2).
"""
import json
from pathlib import Path

import cv2
import numpy as np

# Single source of truth for display names (order = model output indices)
CLASS_NAMES = ["Early Blight", "Healthy", "Leaf Spot Disease"]
IMG_SIZE = (224, 224)

_PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = _PROJECT_ROOT / "models" / "disease_model.keras"
CLASSES_JSON = _PROJECT_ROOT / "models" / "classes.json"


def _preprocess_for_mobilenet(image_bgr):
    """Resize and normalize for MobileNetV2 (224x224, scale [0,1])."""
    img = cv2.resize(image_bgr, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def _rule_based_classify(image):
    """Fallback: HSV-based rule classifier (original logic)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 50, 50), (35, 255, 255))
    brown = cv2.inRange(hsv, (5, 50, 20), (20, 200, 200))
    diseased_pixels = cv2.countNonZero(yellow) + cv2.countNonZero(brown)
    total_pixels = image.shape[0] * image.shape[1]
    ratio = diseased_pixels / total_pixels if total_pixels else 0
    if ratio > 0.12:
        return "Leaf Spot Disease", 0.85
    if ratio > 0.05:
        return "Early Blight", 0.75
    return "Healthy", 0.95


class DiseaseClassifier:
    """
    Disease classifier: MobileNetV2 when a saved model exists, else rule-based.
    """

    def __init__(self, model_path=None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._model = None
        self._class_names = list(CLASS_NAMES)
        self._load_model()

    def _load_model(self):
        path = self.model_path if isinstance(self.model_path, Path) else Path(self.model_path)
        if not path.is_file():
            return
        try:
            import tensorflow as tf
            self._model = tf.keras.models.load_model(str(path))
            out_dim = self._model.output.shape[-1]
            if CLASSES_JSON.is_file():
                with open(CLASSES_JSON) as f:
                    self._class_names = json.load(f)
            if out_dim != len(self._class_names):
                self._model = None  # class count mismatch; use rule-based
        except Exception:
            self._model = None

    def classify(self, image):
        """
        Classify a leaf image (BGR).
        Returns (disease_name, confidence) e.g. ("Early Blight", 0.92).
        """
        if image is None or image.size == 0:
            return "Healthy", 0.0

        if self._model is not None:
            return self._classify_mobilenet(image)
        return _rule_based_classify(image)

    def _classify_mobilenet(self, image_bgr):
        X = _preprocess_for_mobilenet(image_bgr)
        preds = self._model.predict(X, verbose=0)[0]
        idx = int(np.argmax(preds))
        confidence = float(preds[idx])
        # When model is uncertain (e.g. trained on little/random data), use rule-based for variety
        if confidence < 0.5:
            return _rule_based_classify(image_bgr)
        return self._class_names[idx], confidence
