"""
Demo pipeline: YOLO leaf detection on video → crop leaf → MobileNetV2 disease classification.
Uses the same class names and preprocessing as disease_classifier.py.
"""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from disease_classifier import CLASS_NAMES, _preprocess_for_mobilenet

PROJECT_ROOT = Path(__file__).resolve().parent
YOLO_PATH = PROJECT_ROOT / "models" / "yolo_leaf.pt"
DISEASE_MODEL_PATH = PROJECT_ROOT / "models" / "disease_model.keras"
DEFAULT_VIDEO = PROJECT_ROOT / "videos" / "sample.mp4"


def main():
    if not YOLO_PATH.is_file():
        print(f"Error: YOLO model not found: {YOLO_PATH}")
        return
    if not DISEASE_MODEL_PATH.is_file():
        print(f"Error: Disease model not found: {DISEASE_MODEL_PATH}")
        print("Train with: python train_disease_model.py")
        return

    import tensorflow as tf
    disease_model = tf.keras.models.load_model(str(DISEASE_MODEL_PATH))

    yolo = YOLO(str(YOLO_PATH))

    video_path = DEFAULT_VIDEO
    if not video_path.is_file():
        print(f"Error: Video not found: {video_path}")
        print("Place a sample video at videos/sample.mp4 or pass a path.")
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo(frame)

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box)
                leaf = frame[y1:y2, x1:x2]

                if leaf.size == 0:
                    continue

                # Same preprocessing as disease_classifier (BGR → resize → RGB → normalize)
                X = _preprocess_for_mobilenet(leaf)
                pred = disease_model.predict(X, verbose=0)[0]
                idx = int(np.argmax(pred))
                label = CLASS_NAMES[idx]
                conf = float(pred[idx])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} ({conf:.0%})",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        cv2.imshow("Plant Disease Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
