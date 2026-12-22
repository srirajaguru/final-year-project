from pathlib import Path
import time
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = BASE_DIR / "dataset" / "test_video.avi"
OUTPUT_PATH = BASE_DIR / "evidence" / "tracking_output.mp4"

BASE_DIR.joinpath("evidence").mkdir(exist_ok=True)


class ObjectTracker:

    def __init__(self):
        print("Loading YOLOv11 for object tracking...")
        self.model = YOLO("yolo11n.pt")
        print("Model loaded successfully!")

    def track_video(self):

        cap = cv2.VideoCapture(str(VIDEO_PATH))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        input_fps = cap.get(cv2.CAP_PROP_FPS)
        if input_fps <= 0:
            input_fps = 25.0

        writer = cv2.VideoWriter(
            str(OUTPUT_PATH),
            cv2.VideoWriter_fourcc(*"mp4v"),
            input_fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create tracking output video.")

        tracked_ids = set()
        processed_frames = 0
        start_time = time.perf_counter()

        print("\nStarting ByteTrack object tracking...")
        print("Press Q to stop early.")

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                # Track objects and preserve IDs across frames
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
                annotated_frame = result.plot()

                # Collect unique tracking IDs
                if result.boxes is not None and result.boxes.id is not None:
                    ids = result.boxes.id.int().cpu().tolist()
                    tracked_ids.update(ids)

                processed_frames += 1

                elapsed = time.perf_counter() - start_time
                fps = processed_frames / max(elapsed, 0.000001)

                cv2.putText(
                    annotated_frame,
                    f"FPS: {fps:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                writer.write(annotated_frame)

                cv2.imshow("YOLOv11 + ByteTrack", annotated_frame)

                if processed_frames % 30 == 0:
                    print(
                        f"Frames: {processed_frames} | "
                        f"Unique tracked IDs: {len(tracked_ids)} | "
                        f"FPS: {fps:.2f}"
                    )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Tracking stopped by user.")
                    break

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

        total_time = time.perf_counter() - start_time
        average_fps = processed_frames / max(total_time, 0.000001)

        report = BASE_DIR / "evidence" / "tracking_performance.txt"

        with open(report, "w", encoding="utf-8") as file:
            file.write("YOLOv11 + ByteTrack Results\n")
            file.write(f"Frames processed: {processed_frames}\n")
            file.write(f"Unique tracking IDs: {len(tracked_ids)}\n")
            file.write(f"Processing time: {total_time:.2f} seconds\n")
            file.write(f"Average FPS: {average_fps:.2f}\n")

        print("\n========== TRACKING RESULTS ==========")
        print(f"Frames processed: {processed_frames}")
        print(f"Unique tracked IDs: {len(tracked_ids)}")
        print(f"Average FPS: {average_fps:.2f}")
        print(f"Output video: {OUTPUT_PATH}")
        print(f"Report: {report}")
        print("======================================")


if __name__ == "__main__":
    tracker = ObjectTracker()
    tracker.track_video()