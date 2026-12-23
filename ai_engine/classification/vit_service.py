
import cv2
import torch

from PIL import Image
from transformers import AutoImageProcessor, ViTModel


MODEL_NAME = "google/vit-base-patch16-224-in21k"


class ViTFeatureService:

    def __init__(self):

        print("Loading Vision Transformer...")

        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_NAME
        )

        self.model = ViTModel.from_pretrained(
            MODEL_NAME
        )

        self.model.to("cpu")
        self.model.eval()

        print("ViT service loaded successfully!")

    def extract_features(self, frame, boxes, classes, track_ids):

        embeddings = []
        extracted_ids = []

        for box, class_id, track_id in zip(
            boxes, classes, track_ids
        ):

            # COCO class 0 = person
            if int(class_id) != 0:
                continue

            x1, y1, x2, y2 = map(int, box)

            height, width = frame.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            person_crop = frame[y1:y2, x1:x2]

            if person_crop.size == 0:
                continue

            rgb_crop = cv2.cvtColor(
                person_crop,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(rgb_crop)

            inputs = self.processor(
                images=image,
                return_tensors="pt"
            )

            with torch.no_grad():

                outputs = self.model(**inputs)

                feature = outputs.last_hidden_state[:, 0, :]

            embeddings.append(
                feature.squeeze(0).cpu().numpy()
            )

            extracted_ids.append(int(track_id))

        return embeddings, extracted_ids
