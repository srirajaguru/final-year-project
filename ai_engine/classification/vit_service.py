import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTModel


MODEL_NAME = "google/vit-base-patch16-224-in21k"


class ViTFeatureService:
    """Extracts embeddings; this service does not classify incidents."""

    def __init__(self):
        print("Loading Vision Transformer...")
        self.processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        self.model = ViTModel.from_pretrained(MODEL_NAME)
        self.model.to("cpu")
        self.model.eval()
        print("ViT service loaded successfully.")

    def _extract_one(self, crop):
        if crop is None or crop.size == 0:
            return None
        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_crop)
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            outputs = self.model(**inputs)
            feature = outputs.last_hidden_state[:, 0, :]
        return feature.squeeze(0).cpu().numpy()

    def extract_crop_features(self, candidates):
        """Embed selected person or vehicle crops after temporal/spatial fusion."""
        embeddings = []
        extracted_track_keys = []
        for item in candidates:
            feature = self._extract_one(item.get("crop"))
            if feature is None:
                continue
            embeddings.append(feature)
            extracted_track_keys.append((str(item.get("object_class", "person")), int(item["track_id"])))
        return embeddings, extracted_track_keys

    def extract_frame_features(self, frames, batch_size=4):
        """Extract full-frame CLS embeddings for video-level anomaly scoring."""
        valid_frames = [
            frame for frame in frames
            if frame is not None and getattr(frame, "size", 0) > 0
        ]
        if not valid_frames:
            return []

        features = []
        for start in range(0, len(valid_frames), max(1, int(batch_size))):
            batch_frames = valid_frames[start:start + max(1, int(batch_size))]
            images = [
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for frame in batch_frames
            ]
            inputs = self.processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                outputs = self.model(**inputs)
                batch_features = outputs.last_hidden_state[:, 0, :]
            features.extend(
                batch_features.cpu().numpy().astype("float32")
            )
        return features

    def extract_features(self, frame, boxes, classes, track_ids):
        """Backward-compatible frame/box API for existing experiments."""
        candidates = []
        height, width = frame.shape[:2]
        for box, class_id, track_id in zip(boxes, classes, track_ids):
            if int(class_id) != 0:
                continue
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                candidates.append({"track_id": int(track_id), "crop": crop})
        return self.extract_crop_features(candidates)
