
import cv2
import math
import numpy as np

from collections import Counter
from ultralytics import YOLO

from ai_engine.classification.vit_service import (
    ViTFeatureService
)
from ai_engine.analysis.incident_fusion_service import (
    IncidentFusionService
)

from ai_engine.api.backend_client import upload_alerts
print("Loading YOLOv11...")
model = YOLO("yolo11n.pt")

print("Loading ViT...")
vit_service = ViTFeatureService()


class TemporalAnalyzer:

    def __init__(self):

        self.previous_positions = {}
        self.latest_movement = {}

        self.movement_threshold = 0.015
        self.sudden_movement_threshold = 0.15

        self.sudden_movement_events = 0
        self.sudden_movement_history = []

        self.records_processed = 0

    def analyze(self, box, track_id, timestamp, diagonal):

        x1, y1, x2, y2 = box

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        previous = self.previous_positions.get(track_id)

        if previous is None:

            speed = 0.0
            movement = "INITIALIZING"

        else:

            previous_x, previous_y, previous_time = previous

            time_difference = timestamp - previous_time

            if time_difference > 0:

                displacement = math.sqrt(
                    (center_x - previous_x) ** 2
                    + (center_y - previous_y) ** 2
                )

                speed = (
                    displacement / diagonal
                ) / time_difference

                if speed >= self.sudden_movement_threshold:

                    movement = "SUDDEN_MOVEMENT"

                elif speed >= self.movement_threshold:

                    movement = "MOVING"

                else:

                    movement = "STATIONARY"

            else:

                speed = 0.0
                movement = "INITIALIZING"

        previous_movement = self.latest_movement.get(track_id)

        # Count transitions into sudden movement only once
        # until the person returns to another movement state.
        if (
            movement == "SUDDEN_MOVEMENT"
            and previous_movement != "SUDDEN_MOVEMENT"
        ):
            self.sudden_movement_events += 1
            self.sudden_movement_history.append({
                "track_id": int(track_id),
        "timestamp": round(float(timestamp), 3)
    })

        self.previous_positions[track_id] = (
            center_x,
            center_y,
            timestamp
        )

        self.latest_movement[track_id] = movement

        self.records_processed += 1

        return {
            "track_id": track_id,
            "movement": movement,
            "normalized_speed": round(speed, 5)
        }

    def get_summary(self):

        movement_counts = Counter(
            self.latest_movement.values()
        )

        return {
            "tracked_people": len(self.latest_movement),
            "moving_tracks": movement_counts.get("MOVING", 0),
            "stationary_tracks": movement_counts.get("STATIONARY", 0),
            "sudden_movement_tracks": movement_counts.get(
                "SUDDEN_MOVEMENT", 0
            ),
            "sudden_movement_events": self.sudden_movement_events,
            "movement_records": self.records_processed
        }


class SpatialAnalyzer:

    def __init__(self):

        # Normalized restricted-area coordinates.
        # Customize this polygon for your actual camera view.
        self.zone_coordinates = [
            (0.60, 0.30),
            (0.95, 0.30),
            (0.95, 0.90),
            (0.60, 0.90)
        ]

        self.previous_zone_status = {}
        self.events = []

    def analyze(self, box, track_id, frame_width, frame_height, timestamp, frame_number):

        zone = np.array(
            [
                (
                    int(x * frame_width),
                    int(y * frame_height)
                )
                for x, y in self.zone_coordinates
            ],
            dtype=np.int32
        ).reshape((-1, 1, 2))

        x1, y1, x2, y2 = map(int, box)

        # Bottom-center point of the person's bounding box
        foot_x = (x1 + x2) // 2
        foot_y = y2

        inside = (
            cv2.pointPolygonTest(
                zone,
                (foot_x, foot_y),
                False
            ) >= 0
        )

        previous_inside = self.previous_zone_status.get(
            track_id, False
        )

        event = None

        if inside and not previous_inside:

            event = {
                "frame": frame_number,
                "timestamp": round(timestamp, 3),
                "track_id": track_id,
                "event": "RESTRICTED_AREA_ENTRY",
                "position_x": foot_x,
                "position_y": foot_y
            }

            self.events.append(event)

        self.previous_zone_status[track_id] = inside

        return {
            "track_id": track_id,
            "inside_restricted_area": inside,
            "entry_event": event
        }

    def get_summary(self):

        return {
            "restricted_area_entries": len(self.events),
            "events": self.events
        }


def process_video(video_path):

    frame_count = 0

    detection_counts = Counter()
    unique_track_ids = set()

    person_detections = 0

    vit_feature_count = 0
    vit_track_ids = set()

    # Separate analyzer instances for each uploaded video
    temporal_analyzer = TemporalAnalyzer()
    spatial_analyzer = SpatialAnalyzer()
    fusion_service = IncidentFusionService()

    # Read video metadata
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if fps <= 0:
        fps = 25.0

    diagonal = math.sqrt(width ** 2 + height ** 2)

    if diagonal <= 0:
        raise RuntimeError("Invalid video dimensions.")

    # YOLOv11 + ByteTrack
    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        device="cpu",
        conf=0.35,
        imgsz=640,
        verbose=False
    )

    for result in results:

        frame_count += 1

        timestamp = frame_count / fps

        if result.boxes is None:

            continue

        boxes = result.boxes

        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        # Detection statistics
        for class_id in classes:

            class_name = result.names[int(class_id)]

            detection_counts[class_name] += 1

            if class_name == "person":
                person_detections += 1

        if boxes.id is None:

            continue

        track_ids = boxes.id.int().cpu().tolist()

        unique_track_ids.update(track_ids)

        frame = result.orig_img

        frame_height, frame_width = frame.shape[:2]

        # Analyze each tracked person
        for box, class_id, track_id in zip(
            xyxy,
            classes,
            track_ids
        ):

            if int(class_id) != 0:
                continue

            # 1. Temporal analysis
            temporal_result = temporal_analyzer.analyze(
                box,
                track_id,
                timestamp,
                diagonal
            )

            # 2. Spatial analysis
            spatial_result = spatial_analyzer.analyze(
                box,
                track_id,
                frame_width,
                frame_height,
                timestamp,
                frame_count
            )

        # 3. ViT feature extraction every 10 frames
        if frame_count % 10 == 0:

            embeddings, extracted_ids = (
                vit_service.extract_features(
                    frame,
                    xyxy,
                    classes,
                    track_ids
                )
            )

            vit_feature_count += len(embeddings)

            vit_track_ids.update(extracted_ids)
    # 4. Incident fusion
    fusion_results = fusion_service.fuse_events(
    spatial_events=spatial_analyzer.events,

    sudden_movement_events=(
        temporal_analyzer.sudden_movement_history
    ),

    vit_track_ids=vit_track_ids
)
    backend_sync = upload_alerts(
    fusion_results["alerts"]
)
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
        "backend_sync": backend_sync,

        "vit_unique_tracked_persons": len(vit_track_ids),

        "vit_feature_dimensions": 768,
        "incident_fusion": fusion_results,

        "temporal_analysis": temporal_analyzer.get_summary(),

        "spatial_analysis": spatial_analyzer.get_summary(),
        
        

    }
