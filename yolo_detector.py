from ultralytics import YOLO
import cv2

class YOLODetector:
    def __init__(self, model_path="models/yolo_leaf.pt", conf=0.3):
        self.model = YOLO(model_path)
        self.conf = conf

    def detect(self, image):
        """
        Returns:
        detections: list of dicts
        annotated_image: high-quality original image with boxes
        """

        # Keep original image
        original_image = image.copy()

        results = self.model.predict(
            source=original_image,
            conf=self.conf,
            verbose=False
        )

        detections = []

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                # Add small margin for better crop
                margin = 20
                h, w = original_image.shape[:2]

                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(w, x2 + margin)
                y2 = min(h, y2 + margin)

                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "label": "leaf"
                })

                # Draw box on ORIGINAL high-res image
                cv2.rectangle(
                    original_image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    original_image,
                    f"Leaf {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        return detections, original_image