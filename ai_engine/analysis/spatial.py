
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = BASE_DIR / "dataset" / "test_video.avi"
EVIDENCE_DIR = BASE_DIR / "evidence"

OUTPUT_VIDEO = EVIDENCE_DIR / "spatial_analysis.mp4"
OUTPUT_CSV = EVIDENCE_DIR / "spatial_events.csv"

EVIDENCE_DIR.mkdir(exist_ok=True)


class SpatialAnalyzer:

    def __init__(self):

        print("Loading YOLOv11...")
        self.model = YOLO("yolo11n.pt")

        # Normalized polygon coordinates (0 to 1).
        # This example defines a restricted area on the
        # right-hand side of the camera view.
        self.zone_coordinates = [
            (0.60, 0.30),
            (0.95, 0.30),
            (0.95, 0.90),
            (0.60, 0.90)
        ]

        self.previous_zone_status = {}
        self.events = []

    def analyze_video(self):

        cap = cv2.VideoCapture(str(VIDEO_PATH))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        # Convert normalized coordinates to pixel coordinates
        zone = [
            (int(x * width), int(y * height))
            for x, y in self.zone_coordinates
        ]

        zone_polygon = (
            cv2.UMat(
                __import__("numpy").array(
                    zone, dtype="int32"
                )
            ).get()
        )

        writer = cv2.VideoWriter(
            str(OUTPUT_VIDEO),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create output video.")

        frame_number = 0

        print("\nStarting restricted-area analysis...")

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

                # Draw the restricted area
                cv2.polylines(
                    frame,
                    [zone_polygon],
                    True,
                    (0, 0, 255),
                    3
                )

                cv2.putText(
                    frame,
                    "RESTRICTED AREA",
                    (zone[0][0], max(zone[0][1] - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                if result.boxes is not None and result.boxes.id is not None:

                    boxes = result.boxes.xyxy.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy()
                    ids = result.boxes.id.int().cpu().tolist()

                    for box, class_id, track_id in zip(
                        boxes, classes, ids
                    ):

                        # Person class in COCO dataset
                        if int(class_id) != 0:
                            continue

                        x1, y1, x2, y2 = map(int, box)

                        # Use bottom-center point as an estimate
                        # of the person's ground position.
                        foot_x = (x1 + x2) // 2
                        foot_y = y2

                        point = (foot_x, foot_y)

                        inside = (
                            cv2.pointPolygonTest(
                                zone_polygon,
                                point,
                                False
                            ) >= 0
                        )

                        previous_inside = self.previous_zone_status.get(
                            track_id, False
                        )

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

                            print(
                                f"ENTRY ALERT | ID {track_id} | "
                                f"Time: {timestamp:.2f}s"
                            )

                        self.previous_zone_status[track_id] = inside

                        color = (0, 0, 255) if inside else (0, 255, 0)

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            color,
                            2
                        )

                        label = (
                            f"ID {track_id}: "
                            f"{'INSIDE ZONE' if inside else 'OUTSIDE'}"
                        )

                        cv2.putText(
                            frame,
                            label,
                            (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            2
                        )

                writer.write(frame)

                cv2.imshow("Spatial Analysis", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Analysis stopped by user.")
                    break

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

        # Save entry events
        with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            fieldnames = [
                "frame",
                "timestamp",
                "track_id",
                "event",
                "position_x",
                "position_y"
            ]

            csv_writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            csv_writer.writeheader()
            csv_writer.writerows(self.events)

        print("\n========== SPATIAL RESULTS ==========")
        print(f"Frames processed: {frame_number}")
        print(f"Restricted-area entry events: {len(self.events)}")
        print(f"Output video: {OUTPUT_VIDEO}")
        print(f"Event report: {OUTPUT_CSV}")
        print("=====================================")


if __name__ == "__main__":

    analyzer = SpatialAnalyzer()
    analyzer.analyze_video()
