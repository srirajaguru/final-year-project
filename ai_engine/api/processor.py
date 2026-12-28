import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ai_engine.analysis.incident_fusion_service import IncidentFusionService
from ai_engine.classification.vit_service import ViTFeatureService
from ai_engine.classification.anomaly_runtime import VideoAnomalyRuntime
from ai_engine.api.artifacts import create_analysis_directory
from ai_engine.api.backend_client import upload_alerts
from ai_engine.analysis.surveillance_rules import (
    DEFAULT_RESTRICTED_ZONE,
    CrowdDensityDetector,
    LoiteringDetector,
    validate_zone_coordinates,
)


print("Loading YOLOv11...")
model = YOLO("yolo11n.pt")

# ViT and the learned anomaly scorer are loaded lazily on the CPU.
vit_service = None
anomaly_runtime = VideoAnomalyRuntime()
MAX_CANDIDATE_EVIDENCE_IMAGES = 300
CONTEXT_TRACK_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


def get_vit_service():
    global vit_service
    if vit_service is None:
        print("Loading Vision Transformer for fused candidates...")
        vit_service = ViTFeatureService()
    return vit_service


def get_anomaly_model_status():
    """Return checkpoint availability without loading PyTorch weights."""
    return anomaly_runtime.get_status()


class TemporalAnalyzer:
    def __init__(self):
        self.previous_positions = {}
        self.latest_movement = {}
        self.movement_threshold = 0.015
        self.sudden_movement_threshold = 0.15
        self.sudden_movement_events = 0
        self.sudden_movement_history = []
        self.records_processed = 0
        try:
            dwell_seconds = float(os.getenv("LOITERING_DWELL_SECONDS", "20"))
        except ValueError:
            dwell_seconds = 20.0
        self.loitering_detector = LoiteringDetector(
            dwell_seconds=dwell_seconds,
            stationary_speed_threshold=self.movement_threshold,
        )

    def analyze(self, box, track_id, timestamp, diagonal, object_class="person"):
        track_key = (str(object_class), int(track_id))
        x1, y1, x2, y2 = box
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        previous = self.previous_positions.get(track_key)

        if previous is None:
            speed, movement = 0.0, "INITIALIZING"
        else:
            previous_x, previous_y, previous_time = previous
            dt = timestamp - previous_time
            if dt > 0:
                displacement = math.hypot(center_x - previous_x, center_y - previous_y)
                speed = (displacement / diagonal) / dt
                if speed >= self.sudden_movement_threshold:
                    movement = "SUDDEN_MOVEMENT"
                elif speed >= self.movement_threshold:
                    movement = "MOVING"
                else:
                    movement = "STATIONARY"
            else:
                speed, movement = 0.0, "INITIALIZING"

        previous_movement = self.latest_movement.get(track_key)
        sudden_event = (
            movement == "SUDDEN_MOVEMENT"
            and previous_movement != "SUDDEN_MOVEMENT"
        )
        if sudden_event:
            self.sudden_movement_events += 1
            self.sudden_movement_history.append({
                "track_id": int(track_id),
                "object_class": str(object_class),
                "timestamp": round(float(timestamp), 3),
            })

        self.previous_positions[track_key] = (center_x, center_y, timestamp)
        self.latest_movement[track_key] = movement
        self.records_processed += 1
        loitering_event = (
            self.loitering_detector.update(track_id, timestamp, speed)
            if object_class == "person" else None
        )
        return {
            "track_id": int(track_id),
            "object_class": str(object_class),
            "movement": movement,
            "normalized_speed": round(speed, 5),
            "sudden_event": sudden_event,
            "loitering_event": loitering_event,
        }

    def get_summary(self):
        counts = Counter(self.latest_movement.values())
        return {
            "tracked_objects": len(self.latest_movement),
            "tracked_people": sum(1 for object_class, _ in self.latest_movement if object_class == "person"),
            "moving_tracks": counts.get("MOVING", 0),
            "stationary_tracks": counts.get("STATIONARY", 0),
            "sudden_movement_tracks": counts.get("SUDDEN_MOVEMENT", 0),
            "sudden_movement_events": self.sudden_movement_events,
            "movement_records": self.records_processed,
            "loitering_events": len(self.loitering_detector.events),
            "loitering": list(self.loitering_detector.events),
        }


class SpatialAnalyzer:
    def __init__(self, zone_coordinates=None):
        # Camera polygons use normalized [x, y] coordinates.
        self.zone_coordinates = validate_zone_coordinates(zone_coordinates)
        self.previous_zone_status = {}
        self.events = []

    def get_zone_polygon(self, frame_width, frame_height):
        return np.array([
            (int(x * frame_width), int(y * frame_height))
            for x, y in self.zone_coordinates
        ], dtype=np.int32).reshape((-1, 1, 2))

    def analyze(self, box, track_id, frame_width, frame_height, timestamp, frame_number, object_class="person"):
        track_key = (str(object_class), int(track_id))
        zone = self.get_zone_polygon(frame_width, frame_height)
        x1, y1, x2, y2 = map(int, box)
        foot_point = ((x1 + x2) // 2, y2)
        inside = cv2.pointPolygonTest(zone, foot_point, False) >= 0
        previous_inside = self.previous_zone_status.get(track_key, False)
        event = None

        if inside and not previous_inside:
            event = {
                "frame": int(frame_number),
                "timestamp": round(float(timestamp), 3),
                "track_id": int(track_id),
                "object_class": str(object_class),
                "event": "RESTRICTED_AREA_ENTRY",
                "position_x": int(foot_point[0]),
                "position_y": int(foot_point[1]),
            }
            self.events.append(event)

        self.previous_zone_status[track_key] = inside
        return {
            "track_id": int(track_id),
            "object_class": str(object_class),
            "inside_restricted_area": bool(inside),
            "entry_event": event,
        }

    def get_summary(self):
        return {
            "restricted_area_entries": len(self.events),
            "events": self.events,
            "zone_coordinates": self.zone_coordinates,
        }


def _extract_object_crop(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    return crop.copy() if crop.size else None


def _select_candidate_crops(alerts, candidate_crops):
    """Select the nearest captured object crop for track-level fused alerts."""
    selected = []
    for alert in alerts:
        raw_track_id = alert.get("track_id")
        if raw_track_id is None:
            # Video-level anomaly alerts do not have a person track.
            continue
        track_id = int(raw_track_id)
        timestamp = float(alert["timestamp"])
        object_class = alert.get("object_class", "person")
        matching = [
            item for item in candidate_crops
            if item["track_id"] == track_id
            and item.get("object_class", "person") == object_class
        ]
        if not matching:
            continue
        best = min(matching, key=lambda item: abs(item["timestamp"] - timestamp))
        selected.append({
            "track_id": track_id,
            "object_class": object_class,
            "timestamp": best["timestamp"],
            "crop": best["crop"],
        })
    return selected


def _record_candidate_evidence(evidence_dir, evidence_records, frame, track_id, timestamp, object_class=None):
    """Persist candidate-event frames to disk instead of retaining full frames in RAM."""
    if len(evidence_records) >= MAX_CANDIDATE_EVIDENCE_IMAGES:
        return
    candidate_number = len(evidence_records) + 1
    candidate_path = evidence_dir / f".candidate_{candidate_number:05d}.jpg"
    saved = cv2.imwrite(
        str(candidate_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
    if saved:
        evidence_records.append({
            "track_id": None if track_id is None else int(track_id),
            "object_class": object_class,
            "timestamp": float(timestamp),
            "path": candidate_path,
        })


def _finalize_evidence(alerts, evidence_records, evidence_dir, analysis_id):
    """Attach one closest available evidence frame to each alert and clean staging files."""
    evidence_items = []
    used_paths = set()

    for index, alert in enumerate(alerts, start=1):
        track_id = alert.get("track_id")
        timestamp = float(alert.get("timestamp") or 0.0)
        expected_track_id = None if track_id is None else int(track_id)
        matching = [
            item for item in evidence_records
            if item["path"].is_file()
            and item["path"] not in used_paths
            and item["track_id"] == expected_track_id
            and item.get("object_class") == alert.get("object_class")
        ]
        if not matching:
            continue

        best = min(matching, key=lambda item: abs(item["timestamp"] - timestamp))
        destination = evidence_dir / f"event_{index:03d}.jpg"
        os.replace(best["path"], destination)
        used_paths.add(best["path"])
        evidence_url = f"/analysis-jobs/{analysis_id}/evidence/{destination.name}"
        alert["evidence_image_url"] = evidence_url
        alert["evidence_timestamp"] = round(float(best["timestamp"]), 3)
        evidence_items.append({
            "alert_id": alert["alert_id"],
            "incident_type": alert["incident_type"],
            "timestamp": alert.get("timestamp"),
            "url": evidence_url,
        })

    for item in evidence_records:
        path = item["path"]
        if path.exists():
            path.unlink()

    return evidence_items


def _notify_progress(progress_callback, **values):
    """Report progress without allowing UI bookkeeping to interrupt AI inference."""
    if progress_callback is None:
        return
    try:
        progress_callback(values)
    except Exception as exc:
        print(f"Progress update failed: {type(exc).__name__}: {exc}")


def process_video(video_path, progress_callback=None, camera_id=None, zone_coordinates=None):
    frame_count = 0
    detection_counts = Counter()
    unique_track_ids = set()
    person_detections = 0

    temporal_analyzer = TemporalAnalyzer()
    spatial_analyzer = SpatialAnalyzer(
        zone_coordinates if zone_coordinates is not None else DEFAULT_RESTRICTED_ZONE
    )
    fusion_service = IncidentFusionService()
    try:
        crowd_min_people = int(os.getenv("CROWD_MIN_PERSONS", "6"))
    except ValueError:
        crowd_min_people = 6
    try:
        crowd_confirmation_seconds = float(os.getenv("CROWD_CONFIRMATION_SECONDS", "5"))
    except ValueError:
        crowd_confirmation_seconds = 5.0
    crowd_detector = CrowdDensityDetector(crowd_min_people, crowd_confirmation_seconds)

    candidate_crops = []
    candidate_evidence = []
    sampled_video_frames = []
    sampled_video_frame_indices = []
    video_writer = None
    analysis_dir = None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    diagonal = math.hypot(width, height)
    if diagonal <= 0:
        raise RuntimeError("Invalid video dimensions.")

    try:
        configured_sample_count = int(os.getenv("ANOMALY_MAX_SAMPLE_FRAMES", "16"))
    except ValueError:
        configured_sample_count = 16
    max_anomaly_frames = max(1, min(configured_sample_count, 64))
    if total_frame_count > 0:
        anomaly_sample_indices = set(
            np.linspace(
                0, total_frame_count - 1,
                num=min(max_anomaly_frames, total_frame_count),
                dtype=np.int64,
            ).tolist()
        )
    else:
        anomaly_sample_indices = set()

    anomaly_model_initial_status = anomaly_runtime.get_status()
    anomaly_model_available = anomaly_model_initial_status.get("available", False)

    analysis_id, analysis_dir = create_analysis_directory()
    evidence_dir = analysis_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    annotated_video_path = analysis_dir / "annotated_video.mp4"
    progress_interval = max(1, int(round(fps)))
    _notify_progress(
        progress_callback,
        stage="detection_tracking",
        progress=5,
        frames_processed=0,
        total_frames=total_frame_count if total_frame_count > 0 else None,
        message="Running YOLOv11 detection and ByteTrack tracking.",
    )

    try:
        # Stage 1: YOLOv11 detection + Stage 2: ByteTrack tracking.
        results = model.track(
            source=str(video_path),
            stream=True,
            persist=True,
            tracker="bytetrack.yaml",
            device="cpu",
            conf=0.35,
            imgsz=640,
            verbose=False,
        )

        for result in results:
            frame_count += 1
            timestamp = frame_count / fps
            frame = result.orig_img
            if frame is None:
                continue

            zero_based_frame_index = frame_count - 1
            if (
                anomaly_model_available
                and zero_based_frame_index in anomaly_sample_indices
                and len(sampled_video_frames) < max_anomaly_frames
            ):
                sampled_video_frames.append(frame.copy())
                sampled_video_frame_indices.append(zero_based_frame_index)

            annotated_frame = result.plot()
            frame_height, frame_width = frame.shape[:2]
            zone_polygon = spatial_analyzer.get_zone_polygon(frame_width, frame_height)
            cv2.polylines(
                annotated_frame, [zone_polygon], isClosed=True,
                color=(0, 190, 255), thickness=2,
            )

            boxes = result.boxes
            movement_labels = []
            active_person_track_ids = set()

            if boxes is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                classes = boxes.cls.cpu().numpy()

                for class_id in classes:
                    class_name = result.names[int(class_id)]
                    detection_counts[class_name] += 1
                    if class_name == "person":
                        person_detections += 1

                if boxes.id is not None:
                    track_ids = boxes.id.int().cpu().tolist()
                    unique_track_ids.update(track_ids)

                    for box, class_id, track_id in zip(xyxy, classes, track_ids):
                        object_class = result.names[int(class_id)]
                        if object_class not in CONTEXT_TRACK_CLASSES:
                            continue
                        if object_class == "person":
                            active_person_track_ids.add(int(track_id))

                        # Stage 3: temporal analysis for people and relevant vehicles.
                        temporal_result = temporal_analyzer.analyze(
                            box, track_id, timestamp, diagonal,
                            object_class=object_class,
                        )

                        # Stage 4: spatial context for every supported tracked class.
                        spatial_result = spatial_analyzer.analyze(
                            box, track_id, frame_width, frame_height,
                            timestamp, frame_count, object_class=object_class,
                        )
                        movement_labels.append((
                            int(box[0]), max(18, int(box[1]) - 8),
                            object_class,
                            temporal_result["movement"],
                            temporal_result["normalized_speed"],
                            spatial_result["inside_restricted_area"],
                            bool(temporal_result["loitering_event"]),
                        ))

                        if (
                            temporal_result["sudden_event"]
                            or spatial_result["entry_event"]
                            or temporal_result["loitering_event"]
                        ):
                            crop = _extract_object_crop(frame, box)
                            if crop is not None:
                                candidate_crops.append({
                                    "track_id": int(track_id),
                                    "object_class": object_class,
                                    "timestamp": float(timestamp),
                                    "crop": crop,
                                })
                            _record_candidate_evidence(
                                evidence_dir, candidate_evidence, frame,
                                track_id, timestamp, object_class=object_class,
                            )

            crowd_event = crowd_detector.update(active_person_track_ids, timestamp, frame_count)
            if crowd_event:
                _record_candidate_evidence(
                    evidence_dir, candidate_evidence, frame, None, timestamp
                )

            for x, y, object_class, movement, speed, inside_zone, is_loitering in movement_labels:
                label = (
                    f"{object_class.upper()}: LOITERING | v={speed:.3f}"
                    if is_loitering
                    else f"{object_class.upper()}: {movement} | v={speed:.3f}"
                )
                cv2.putText(
                    annotated_frame, label, (max(4, x), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    annotated_frame, label, (max(4, x), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 80, 30) if inside_zone else (90, 90, 90), 1,
                    cv2.LINE_AA,
                )

            banner = f"SMART CCTV | Frame {frame_count} | {timestamp:.2f}s"
            cv2.putText(
                annotated_frame, banner, (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 3,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated_frame, banner, (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1,
                cv2.LINE_AA,
            )

            if video_writer is None:
                output_height, output_width = annotated_frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(
                    str(annotated_video_path), fourcc, fps,
                    (output_width, output_height),
                )
                if not video_writer.isOpened():
                    video_writer.release()
                    video_writer = None
                    raise RuntimeError(
                        "OpenCV could not create the annotated MP4. "
                        "Check that the installed OpenCV build supports the mp4v codec."
                    )

            video_writer.write(annotated_frame)

            if (
                frame_count % progress_interval == 0
                or (total_frame_count > 0 and frame_count >= total_frame_count)
            ):
                if total_frame_count > 0:
                    frame_progress = min(frame_count / total_frame_count, 1.0)
                    progress = 5 + int(frame_progress * 68)
                else:
                    progress = min(70, 5 + frame_count // progress_interval)
                _notify_progress(
                    progress_callback,
                    stage="detection_tracking",
                    progress=progress,
                    frames_processed=frame_count,
                    total_frames=total_frame_count if total_frame_count > 0 else None,
                    message="Detecting objects, tracking people and analyzing movement.",
                )

        if video_writer is not None:
            video_writer.release()
            video_writer = None

        if frame_count == 0 or not annotated_video_path.is_file():
            raise RuntimeError("The video decoder did not produce any frames.")

        _notify_progress(
            progress_callback,
            stage="incident_fusion",
            progress=78,
            frames_processed=frame_count,
            total_frames=total_frame_count if total_frame_count > 0 else None,
            message="Combining temporal and spatial incident signals.",
        )

        # Stage 5: fuse temporal + spatial signals; no ViT input at this stage.
        fusion_results = fusion_service.fuse_events(
            spatial_events=spatial_analyzer.events,
            sudden_movement_events=temporal_analyzer.sudden_movement_history,
            loitering_events=temporal_analyzer.loitering_detector.events,
            crowd_events=crowd_detector.events,
        )

        _notify_progress(
            progress_callback,
            stage="vit_enrichment",
            progress=82,
            frames_processed=frame_count,
            total_frames=total_frame_count if total_frame_count > 0 else None,
            message="Extracting Vision Transformer features for candidate events.",
        )

        # Stage 6: ViT embedding extraction only for fused track-level candidate crops.
        selected_crops = _select_candidate_crops(
            fusion_results["alerts"], candidate_crops
        )
        feature_track_keys = set()
        vit_feature_count = 0

        if selected_crops:
            embeddings, extracted_track_keys = get_vit_service().extract_crop_features(
                selected_crops
            )
            vit_feature_count = len(embeddings)
            feature_track_keys.update(extracted_track_keys)

        _notify_progress(
            progress_callback,
            stage="anomaly_scoring",
            progress=88,
            frames_processed=frame_count,
            total_frames=total_frame_count if total_frame_count > 0 else None,
            message="Running optional learned video-anomaly scoring.",
        )

        # Stage 7: score the whole video when a trained MIL checkpoint exists.
        anomaly_model_result = anomaly_model_initial_status
        if anomaly_model_available and sampled_video_frames:
            try:
                full_frame_embeddings = get_vit_service().extract_frame_features(
                    sampled_video_frames, batch_size=4
                )
                anomaly_model_result = anomaly_runtime.score(
                    np.asarray(full_frame_embeddings, dtype=np.float32)
                )

                if anomaly_model_result["is_anomalous"]:
                    best_index = anomaly_model_result["best_segment_index"]
                    if 0 <= best_index < len(sampled_video_frames):
                        best_frame = sampled_video_frames[best_index]
                        anomaly_timestamp = sampled_video_frame_indices[best_index] / fps
                        _record_candidate_evidence(
                            evidence_dir, candidate_evidence, best_frame,
                            None, anomaly_timestamp,
                        )
                        fusion_service.add_video_anomaly_candidate(
                            anomaly_model_result,
                            timestamp=anomaly_timestamp,
                        )
            except Exception as exc:
                anomaly_model_result = {
                    "available": True,
                    "loaded": False,
                    "status": "inference_error",
                    "model": "UCF-Crime ViT + MIL video anomaly scorer",
                    "message": f"{type(exc).__name__}: {exc}",
                }
        elif anomaly_model_result.get("available"):
            anomaly_model_result = {
                **anomaly_model_result,
                "status": "no_sampled_frames",
                "message": "The source video did not yield frames for anomaly scoring.",
            }

        # ViT is the final selective visual-evidence stage, after multi-signal fusion.
        fusion_service.attach_vit_features(
            fusion_results["alerts"], feature_track_keys, feature_dimensions=768
        )

        fusion_results["total_alerts"] = len(fusion_results["alerts"])
        evidence_items = _finalize_evidence(
            fusion_results["alerts"], candidate_evidence, evidence_dir, analysis_id
        )

        _notify_progress(
            progress_callback,
            stage="alert_synchronization",
            progress=94,
            frames_processed=frame_count,
            total_frames=total_frame_count if total_frame_count > 0 else None,
            message="Sending generated incident candidates to Django.",
        )

        # Stage 8: final enriched candidate alerts are sent to Django.
        backend_sync = upload_alerts(fusion_results["alerts"], camera_id=camera_id)

        artifacts = {
            "analysis_id": analysis_id,
            "annotated_video_url": f"/analysis-jobs/{analysis_id}/video",
            "report_url": f"/analysis-jobs/{analysis_id}/report",
            "evidence_images": evidence_items,
        }

        output = {
            "analysis_id": analysis_id,
            "camera_id": camera_id,
            "frames_processed": frame_count,
            "annotated_video_frames": frame_count,
            "total_detections": int(sum(detection_counts.values())),
            "person_detections": person_detections,
            "unique_tracked_objects": len(unique_track_ids),
            "tracking_ids": sorted(unique_track_ids),
            "detection_counts": dict(detection_counts),
            "vit_feature_samples": vit_feature_count,
            "vit_unique_tracked_objects": len(feature_track_keys),
            "vit_unique_tracked_persons": sum(
                1 for object_class, _ in feature_track_keys if object_class == "person"
            ),
            "vit_feature_dimensions": 768,
            "learned_anomaly_model": anomaly_model_result,
            "learned_anomaly_sampled_frames": len(sampled_video_frames),
            "incident_fusion": fusion_results,
            "temporal_analysis": temporal_analyzer.get_summary(),
            "spatial_analysis": spatial_analyzer.get_summary(),
            "crowd_analysis": {
                "threshold_people": crowd_detector.min_people,
                "confirmation_seconds": crowd_detector.confirmation_seconds,
                "events": list(crowd_detector.events),
            },
            "backend_sync": backend_sync,
            "artifacts": artifacts,
        }

        report_path = analysis_dir / "report.json"
        report_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        _notify_progress(
            progress_callback,
            stage="finalizing",
            progress=98,
            frames_processed=frame_count,
            total_frames=total_frame_count if total_frame_count > 0 else None,
            message="Saving annotated video, evidence images and analysis report.",
        )
        return output

    except Exception:
        if video_writer is not None:
            video_writer.release()
        shutil.rmtree(analysis_dir, ignore_errors=True)
        raise
