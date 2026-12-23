
from ultralytics import YOLO
from collections import Counter

from ai_engine.classification.vit_service import (
    ViTFeatureService
)


print("Loading YOLOv11...")
model = YOLO("yolo11n.pt")

# Load ViT once and reuse it
vit_service = ViTFeatureService()


def process_video(video_path):

    frame_count = 0

    detection_counts = Counter()

    unique_track_ids = set()

    person_detections = 0

    vit_feature_count = 0
    vit_track_ids = set()

    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    for result in results:

        frame_count += 1

        if result.boxes is None:
            continue

        boxes = result.boxes

        classes = boxes.cls.cpu().tolist()

        for class_id in classes:

            class_name = result.names[int(class_id)]

            detection_counts[class_name] += 1

            if class_name == "person":
                person_detections += 1

        if boxes.id is None:
            continue

        track_ids = boxes.id.int().cpu().tolist()

        unique_track_ids.update(track_ids)

        # Run ViT every 10th frame
        if frame_count % 10 == 0:

            xyxy = boxes.xyxy.cpu().numpy()
            class_array = boxes.cls.cpu().numpy()

            embeddings, extracted_ids = (
                vit_service.extract_features(
                    result.orig_img,
                    xyxy,
                    class_array,
                    track_ids
                )
            )

            vit_feature_count += len(embeddings)

            vit_track_ids.update(extracted_ids)

    return {
        "frames_processed": frame_count,

        "total_detections": sum(
            detection_counts.values()
        ),

        "person_detections": person_detections,

        "unique_tracked_objects": len(unique_track_ids),

        "tracking_ids": sorted(unique_track_ids),

        "detection_counts": dict(detection_counts),

        "vit_feature_samples": vit_feature_count,

        "vit_unique_tracked_persons": len(vit_track_ids),

        "vit_feature_dimensions": 768
    }
