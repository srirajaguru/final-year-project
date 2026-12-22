from pathlib import Path
import csv
import math
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = BASE_DIR / "dataset" / "test_video.avi"
EVIDENCE_DIR = BASE_DIR / "evidence"
CSV_PATH = EVIDENCE_DIR / "temporal_analysis.csv"

EVIDENCE_DIR.mkdir(exist_ok=True)


class TemporalAnalyzer:

    def __init__(self):
        print("Loading YOLOv11...")
        self.model = YOLO("yolo11n.pt")

        # Previous position of each tracked person
        self.previous_positions = {}

        # Store movement history
        self.movement_history = []

        # Movement thresholds, relative to frame diagonal per second
        self.movement_threshold = 0.015
        self.sudden_movement_threshold = 0.15

    def analyze_video(self):

        cap = cv2.VideoCapture(str(VIDEO_PATH))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        diagonal = math.sqrt(width ** 2 + height ** 2)

        frame_number = 0

        print("\nStarting temporal movement analysis...")

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                timestamp = frame_number / fps

                results = self.model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    device="cpu",
                    conf=0.35,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

                if result.boxes is None or result.boxes.id is None:
                    continue

                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()

                for box, class_id, track_id in zip(boxes, classes, ids):

                    # Analyze people only
                    if int(class_id) != 0:
                        continue

                    x1, y1, x2, y2 = box

                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    bbox_width = x2 - x1
                    bbox_height = y2 - y1

                    current_position = (center_x, center_y)

                    previous = self.previous_positions.get(track_id)

                    if previous is None:
                        speed = 0.0
                        movement = "INITIALIZING"
                        vertical_change = 0.0

                    else:
                        previous_x, previous_y, previous_time = previous

                        time_difference = timestamp - previous_time

                        if time_difference > 0:

                            displacement = math.sqrt(
                                (center_x - previous_x) ** 2
                                + (center_y - previous_y) ** 2
                            )

                            # Normalize speed by frame diagonal
                            speed = (
                                displacement / diagonal
                            ) / time_difference

                            vertical_change = (
                                center_y - previous_y
                            ) / diagonal

                            if speed >= self.sudden_movement_threshold:
                                movement = "SUDDEN_MOVEMENT"

                            elif speed >= self.movement_threshold:
                                movement = "MOVING"

                            else:
                                movement = "STATIONARY"

                        else:
                            speed = 0.0
                            movement = "INITIALIZING"
                            vertical_change = 0.0

                    self.previous_positions[track_id] = (
                        center_x,
                        center_y,
                        timestamp
                    )

                    record = {
                        "frame": frame_number,
                        "timestamp": round(timestamp, 3),
                        "track_id": track_id,
                        "center_x": round(center_x, 2),
                        "center_y": round(center_y, 2),
                        "bbox_width": round(bbox_width, 2),
                        "bbox_height": round(bbox_height, 2),
                        "normalized_speed": round(speed, 5),
                        "vertical_change": round(vertical_change, 5),
                        "movement": movement
                    }

                    self.movement_history.append(record)

                    # Display tracking and movement information
                    x1, y1, x2, y2 = map(
                        int, (x1, y1, x2, y2)
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    label = f"ID {track_id}: {movement}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

                cv2.imshow("Temporal Movement Analysis", frame)

                if frame_number % 100 == 0:
                    print(
                        f"Processed frames: {frame_number} | "
                        f"Tracked people: {len(self.previous_positions)}"
                    )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Analysis stopped by user.")
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

        # Export movement history
        if self.movement_history:

            with open(
                CSV_PATH,
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=self.movement_history[0].keys()
                )

                writer.writeheader()
                writer.writerows(self.movement_history)

        print("\n========== TEMPORAL RESULTS ==========")
        print(f"Frames processed: {frame_number}")
        print(f"Movement records: {len(self.movement_history)}")
        print(f"Unique tracked IDs: {len(self.previous_positions)}")
        print(f"CSV output: {CSV_PATH}")
        print("======================================")


if __name__ == "__main__":
    analyzer = TemporalAnalyzer()
    analyzer.analyze_video()