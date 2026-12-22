
from pathlib import Path
from ultralytics import YOLO
import cv2
import urllib.request


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"
EVIDENCE_DIR = BASE_DIR / "evidence"

MODEL_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)


class YOLODetector:

    def __init__(self, model_name="yolo11n.pt"):
        print("Loading YOLOv11 model...")

        # CPU-based inference
        self.model = YOLO(model_name)

        print("YOLOv11 loaded successfully!")

    def detect_image(self, image_path):

        results = self.model.predict(
            source=str(image_path),
            device="cpu",
            conf=0.35,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes
        annotated_image = result.plot()

        output_path = EVIDENCE_DIR / "first_detection.jpg"

        cv2.imwrite(str(output_path), annotated_image)

        print("\nDetection Results:")

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = self.model.names[class_id]

            print(
                f"Object: {class_name} | "
                f"Confidence: {confidence:.2f}"
            )

        print(f"\nOutput saved: {output_path}")

        return result


if __name__ == "__main__":

    image_path = BASE_DIR / "dataset" / "test_bus.jpg"

    # Download sample image if it does not exist
    if not image_path.exists():
        print("Downloading sample image...")

        url = "https://ultralytics.com/images/bus.jpg"

        urllib.request.urlretrieve(url, image_path)

    detector = YOLODetector()

    detector.detect_image(image_path)
