from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image
from transformers import AutoImageProcessor, ViTModel
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = BASE_DIR / "dataset" / "test_video.avi"
EVIDENCE_DIR = BASE_DIR / "evidence"

FEATURES_PATH = EVIDENCE_DIR / "vit_features.npz"

MODEL_NAME = "google/vit-base-patch16-224-in21k"


class ViTFeatureExtractor:

    def __init__(self):

        print("Loading YOLOv11...")
        self.yolo = YOLO("yolo11n.pt")

        print("Loading pretrained Vision Transformer...")
        self.processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        self.vit = ViTModel.from_pretrained(MODEL_NAME)

        # CPU inference
        self.vit.eval()
        self.vit.to("cpu")

        print("YOLOv11 and ViT loaded successfully!")

    def extract_features(self):

        cap = cv2.VideoCapture(str(VIDEO_PATH))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

        frame_number = 0
        embeddings = []
        track_ids = []
        frame_numbers = []

        print("\nStarting YOLO + ByteTrack + ViT pipeline...")

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                # YOLO detection and ByteTrack tracking
                results = self.yolo.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    device="cpu",
                    conf=0.35,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

                if result.boxes is None:
                    continue

                if result.boxes.id is None:
                    continue

                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()

                # Run ViT on every 10th frame
                if frame_number % 10 != 0:
                    continue

                for box, class_id, track_id in zip(boxes, classes, ids):

                    # COCO class 0 = person
                    if int(class_id) != 0:
                        continue

                    x1, y1, x2, y2 = map(int, box)

                    # Keep crop coordinates inside the frame
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(frame.shape[1], x2)
                    y2 = min(frame.shape[0], y2)

                    person_crop = frame[y1:y2, x1:x2]

                    if person_crop.size == 0:
                        continue

                    # OpenCV BGR to RGB
                    rgb_crop = cv2.cvtColor(
                        person_crop,
                        cv2.COLOR_BGR2RGB
                    )

                    image = Image.fromarray(rgb_crop)

                    inputs = self.processor(
                        images=image,
                        return_tensors="pt"
                    )

                    # Extract ViT CLS-token features
                    with torch.no_grad():

                        outputs = self.vit(**inputs)

                        feature = outputs.last_hidden_state[:, 0, :]

                    embeddings.append(
                        feature.squeeze(0).cpu().numpy()
                    )

                    track_ids.append(track_id)
                    frame_numbers.append(frame_number)

                if frame_number % 100 == 0:
                    print(
                        f"Processed frames: {frame_number} | "
                        f"Features extracted: {len(embeddings)}"
                    )

        finally:
            cap.release()

        EVIDENCE_DIR.mkdir(exist_ok=True)

        if not embeddings:
            print("No person features were extracted.")
            print("Check whether the video contains detectable people.")
            return

        # Save embeddings and their tracking information
        np.savez_compressed(
            FEATURES_PATH,
            embeddings=np.array(embeddings),
            track_ids=np.array(track_ids),
            frame_numbers=np.array(frame_numbers)
        )

        print("\n========== ViT RESULTS ==========")
        print(f"Features extracted: {len(embeddings)}")
        print(f"Feature dimensions: {embeddings[0].shape[0]}")
        print(f"Unique tracked IDs: {len(set(track_ids))}")
        print(f"Saved file: {FEATURES_PATH}")
        print("=================================")


if __name__ == "__main__":

    extractor = ViTFeatureExtractor()
    extractor.extract_features()