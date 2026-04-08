import cv2
import os
from yolo_detector import YOLOLeafDetector

detector = YOLOLeafDetector()

image_folder = "dataset/test/images"
image_name = os.listdir(image_folder)[0]
image_path = os.path.join(image_folder, image_name)

img = cv2.imread(image_path)

detections, annotated = detector.detect(img)

print(f"Detected {len(detections)} leaves")

# Save output instead of showing
output_path = "yolo_output.jpg"
cv2.imwrite(output_path, annotated)

print(f"Annotated image saved as {output_path}")
