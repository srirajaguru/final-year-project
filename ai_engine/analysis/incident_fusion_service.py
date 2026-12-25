from datetime import datetime, timezone
import uuid


class IncidentFusionService:
    """Combines temporal and spatial signals before ViT enrichment."""

    def __init__(self, time_window=5.0):
        self.time_window = float(time_window)
        self.alerts = []
        self.run_id = uuid.uuid4().hex[:12]

    def _new_alert(self, track_id, timestamp, incident_type, evidence):
        self.alerts.append({
            "alert_id": f"AI-{self.run_id}-{len(self.alerts) + 1:05d}",
            "track_id": int(track_id),
            "timestamp": round(float(timestamp), 3),
            "incident_type": incident_type,
            "severity": "HIGH" if incident_type == "RESTRICTED_AREA_ENTRY" else "MEDIUM",
            "evidence": list(evidence),
            "vit_features_available": False,
            "vit_feature_dimensions": None,
            "status": "PENDING_REVIEW",
            "requires_human_review": True,
        })

    def fuse_events(self, spatial_events, sudden_movement_events):
        self.alerts = []
        used_movements = set()

        for spatial_event in sorted(spatial_events, key=lambda e: float(e["timestamp"])):
            track_id = int(spatial_event["track_id"])
            timestamp = float(spatial_event["timestamp"])
            matching_index = None

            for index, movement in enumerate(sudden_movement_events):
                if index in used_movements:
                    continue
                if int(movement["track_id"]) != track_id:
                    continue
                if abs(float(movement["timestamp"]) - timestamp) <= self.time_window:
                    matching_index = index
                    break

            evidence = ["RESTRICTED_AREA_ENTRY"]
            incident_type = "RESTRICTED_AREA_ENTRY"
            if matching_index is not None:
                used_movements.add(matching_index)
                evidence.append("SUDDEN_MOVEMENT")
                incident_type = "MULTIPLE_SIGNALS"

            self._new_alert(track_id, timestamp, incident_type, evidence)

        for index, movement in enumerate(sudden_movement_events):
            if index in used_movements:
                continue
            self._new_alert(
                track_id=movement["track_id"],
                timestamp=movement["timestamp"],
                incident_type="SUDDEN_MOVEMENT_ANOMALY",
                evidence=["SUDDEN_MOVEMENT"],
            )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_alerts": len(self.alerts),
            "alerts": self.alerts,
        }

    def add_video_anomaly_candidate(self, anomaly_result, timestamp=None):
        """Append one general video-level anomaly candidate from the trained MIL head."""
        score = float(anomaly_result["video_score"])
        threshold = float(anomaly_result["threshold"])
        if not 0.0 <= score <= 1.0 or not 0.0 <= threshold <= 1.0:
            raise ValueError("Anomaly score and threshold must be between 0 and 1.")
        if score < threshold:
            return None

        alert = {
            "alert_id": f"AI-{self.run_id}-{len(self.alerts) + 1:05d}",
            "track_id": None,
            "timestamp": None if timestamp is None else round(float(timestamp), 3),
            "incident_type": "GENERAL_ANOMALY",
            # Severity is deliberately conservative until event-specific calibration.
            "severity": "MEDIUM",
            "evidence": [
                "UCF_CRIME_MIL_VIDEO_ANOMALY",
                f"ANOMALY_SCORE:{score:.4f}",
                f"MODEL_THRESHOLD:{threshold:.4f}",
            ],
            "vit_features_available": True,
            "vit_feature_dimensions": 768,
            "anomaly_score": round(score, 6),
            "anomaly_threshold": round(threshold, 6),
            "model_name": anomaly_result.get("model", "UCF-Crime MIL"),
            "status": "PENDING_REVIEW",
            "requires_human_review": True,
        }
        self.alerts.append(alert)
        return alert

    def attach_vit_features(self, alerts, feature_track_ids, feature_dimensions=768):
        """Attach embedding availability only; never infer a class from embeddings."""
        available = {int(track_id) for track_id in feature_track_ids}
        for alert in alerts:
            raw_track_id = alert.get("track_id")
            if raw_track_id is None:
                # Video-level alerts already describe full-frame ViT features.
                continue
            has_features = int(raw_track_id) in available
            alert["vit_features_available"] = has_features
            alert["vit_feature_dimensions"] = feature_dimensions if has_features else None
            if has_features and "VIT_FEATURES_AVAILABLE" not in alert["evidence"]:
                alert["evidence"].append("VIT_FEATURES_AVAILABLE")
        return alerts
