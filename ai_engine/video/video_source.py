from pathlib import Path
import time
import cv2
from ultralytics import YOLO

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "dataset"
EVIDENCE_DIR = BASE_DIR / "evidence"

VIDEO_PATH = DATASET_DIR / "test_video.avi"
OUTPUT_PATH = EVIDENCE_DIR / "video_detection.mp4"

EVIDENCE_DIR.mkdir(exist_ok=True)


class YOLOVideoDetector:

    def __init__(self, model_name="yolo11n.pt"):
        print("Loading YOLOv11 model...")
        self.model = YOLO(model_name)
        print("YOLOv11 loaded successfully!")

    def detect_video(self, video_path):

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        input_fps = cap.get(cv2.CAP_PROP_FPS)
        if input_fps <= 0:
            input_fps = 25.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(OUTPUT_PATH),
            fourcc,
            input_fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create output video.")

        processed_frames = 0
        start_time = time.perf_counter()

        print("\nStarting video detection...")
        print("Press Q to stop the video early.\n")

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                # YOLOv11 inference on CPU
                results = self.model.predict(
                    source=frame,
                    device="cpu",
                    conf=0.35,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]
                annotated_frame = result.plot()

                processed_frames += 1

                # Calculate average processing FPS so far
                elapsed = time.perf_counter() - start_time
                average_fps = processed_frames / max(elapsed, 0.000001)

                # Display FPS on the frame
                cv2.putText(
                    annotated_frame,
                    f"FPS: {average_fps:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                # Save annotated frame
                writer.write(annotated_frame)

                # Display detection
                cv2.imshow("YOLOv11 Video Detection", annotated_frame)

                if processed_frames % 30 == 0:
                    print(
                        f"Processed: {processed_frames} frames | "
                        f"Average FPS: {average_fps:.2f}"
                    )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nStopped by user.")
                    break

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

        total_time = time.perf_counter() - start_time
        average_fps = processed_frames / max(total_time, 0.000001)

        print("\n========== VIDEO RESULTS ==========")
        print(f"Input video FPS: {input_fps:.2f}")
        print(f"Frames processed: {processed_frames}")
        print(f"Total processing time: {total_time:.2f} seconds")
        print(f"Average processing FPS: {average_fps:.2f}")
        print(f"Output video: {OUTPUT_PATH}")
        print("===================================")

        # Save performance measurements
        report_path = EVIDENCE_DIR / "video_performance.txt"

        with open(report_path, "w", encoding="utf-8") as file:
            file.write("YOLOv11 Video Detection Performance\n")
            file.write(f"Frames processed: {processed_frames}\n")
            file.write(f"Processing time: {total_time:.2f} seconds\n")
            file.write(f"Average FPS: {average_fps:.2f}\n")
            file.write(f"Input video FPS: {input_fps:.2f}\n")

        print(f"Performance report saved: {report_path}")


if __name__ == "__main__":

    if not VIDEO_PATH.exists():
        print("Video file not found!")
        print(f"Please place a video at: {VIDEO_PATH}")
    else:
        detector = YOLOVideoDetector()
        detector.detect_video(VIDEO_PATH)