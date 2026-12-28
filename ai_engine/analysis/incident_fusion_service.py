from datetime import datetime, timezone
import uuid


class IncidentFusionService:
    """Correlate temporal and spatial signals into reviewable incident candidates."""

    def __init__(self, time_window=5.0):
        self.time_window = float(time_window)
        self.alerts = []
        self.run_id = uuid.uuid4().hex[:12]

    def _new_alert(self, track_id, timestamp, incident_type, evidence, object_class="person", signal_count=1):
        severity = (
            "HIGH"
            if incident_type in {
                "RESTRICTED_AREA_ENTRY",
                "VEHICLE_ZONE_ENTRY",
                "OBJECT_ZONE_ENTRY",
                "MULTIPLE_SIGNALS",
            }
            else "MEDIUM"
        )
        self.alerts.append({
            "alert_id": f"AI-{self.run_id}-{len(self.alerts) + 1:05d}",
            "track_id": None if track_id is None else int(track_id),
            "object_class": object_class,
            "timestamp": round(float(timestamp), 3),
            "incident_type": incident_type,
            "severity": severity,
            "evidence": list(dict.fromkeys(evidence)),
            "signal_count": int(signal_count),
            "fusion_window_seconds": self.time_window,
            "vit_features_available": False,
            "vit_feature_dimensions": None,
            "visual_verification_status": "AWAITING_VIT_ENRICHMENT",
            "status": "PENDING_REVIEW",
            "requires_human_review": True,
        })

    def fuse_events(self, spatial_events, sudden_movement_events, loitering_events=None, crowd_events=None):
        self.alerts = []
        loitering_events = loitering_events or []
        crowd_events = crowd_events or []
        timeline = []
        for event in spatial_events:
            timeline.append({
                "timestamp": float(event["timestamp"]),
                "track_id": int(event["track_id"]),
                "object_class": event.get("object_class", "person"),
                "signal": "RESTRICTED_AREA_ENTRY",
                "details": ["RESTRICTED_AREA_ENTRY"],
            })
        for event in sudden_movement_events:
            timeline.append({
                "timestamp": float(event["timestamp"]),
                "track_id": int(event["track_id"]),
                "object_class": event.get("object_class", "person"),
                "signal": "SUDDEN_MOVEMENT",
                "details": ["SUDDEN_MOVEMENT"],
            })
        for event in loitering_events:
            timeline.append({
                "timestamp": float(event["timestamp"]),
                "track_id": int(event["track_id"]),
                "object_class": event.get("object_class", "person"),
                "signal": "LOITERING",
                "details": [
                    "LOITERING",
                    f"STATIONARY_DWELL_SECONDS:{float(event.get('dwell_seconds', 0)):.1f}",
                ],
            })

        timeline.sort(key=lambda item: item["timestamp"])
        grouped = []
        active_groups = {}
        for signal in timeline:
            key = (signal["object_class"], signal["track_id"])
            group = active_groups.get(key)
            if group is None or signal["timestamp"] - group["timestamp"] > self.time_window:
                group = {
                    "object_class": signal["object_class"],
                    "track_id": signal["track_id"],
                    "timestamp": signal["timestamp"],
                    "signals": [],
                    "evidence": [],
                }
                grouped.append(group)
                active_groups[key] = group
            group["signals"].append(signal["signal"])
            group["evidence"].extend(signal["details"])

        for group in grouped:
            object_class = group["object_class"]
            signals = list(dict.fromkeys(group["signals"]))
            if len(signals) > 1:
                incident_type = "MULTIPLE_SIGNALS"
            elif signals[0] == "RESTRICTED_AREA_ENTRY":
                if object_class == "person":
                    incident_type = "RESTRICTED_AREA_ENTRY"
                elif object_class in {"bicycle", "car", "motorcycle", "bus", "truck"}:
                    incident_type = "VEHICLE_ZONE_ENTRY"
                else:
                    incident_type = "OBJECT_ZONE_ENTRY"
            elif signals[0] == "SUDDEN_MOVEMENT":
                if object_class == "person":
                    incident_type = "SUDDEN_MOVEMENT_ANOMALY"
                elif object_class in {"bicycle", "car", "motorcycle", "bus", "truck"}:
                    incident_type = "VEHICLE_ANOMALY"
                else:
                    incident_type = "OBJECT_MOTION_ANOMALY"
            else:
                incident_type = "LOITERING"

            self._new_alert(
                group["track_id"], group["timestamp"], incident_type,
                group["evidence"], object_class=object_class,
                signal_count=len(signals),
            )

        # Crowd density is a scene-level signal, not a person-track identity.
        for event in crowd_events:
            self._new_alert(
                None, event["timestamp"], "CROWD_ANOMALY",
                [
                    "CROWD_DENSITY_THRESHOLD",
                    f"PEOPLE_COUNT:{int(event.get('people_count', 0))}",
                    f"CROWD_DURATION_SECONDS:{float(event.get('duration_seconds', 0)):.1f}",
                ],
                object_class=None,
            )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_alerts": len(self.alerts), "alerts": self.alerts,
        }

    def add_video_anomaly_candidate(self, anomaly_result, timestamp=None):
        score = float(anomaly_result["video_score"])
        threshold = float(anomaly_result["threshold"])
        if not 0.0 <= score <= 1.0 or not 0.0 <= threshold <= 1.0:
            raise ValueError("Anomaly score and threshold must be between 0 and 1.")
        if score < threshold:
            return None
        alert = {
            "alert_id": f"AI-{self.run_id}-{len(self.alerts) + 1:05d}",
            "track_id": None, "object_class": None,
            "timestamp": None if timestamp is None else round(float(timestamp), 3),
            "incident_type": "GENERAL_ANOMALY", "severity": "MEDIUM",
            "evidence": [
                "UCF_CRIME_MIL_VIDEO_ANOMALY",
                f"ANOMALY_SCORE:{score:.4f}",
                f"MODEL_THRESHOLD:{threshold:.4f}",
            ],
            "signal_count": 1,
            "fusion_window_seconds": self.time_window,
            "vit_features_available": True,
            "vit_feature_dimensions": 768,
            "visual_verification_status": "VIDEO_ANOMALY_SCORE_AVAILABLE_REVIEW_REQUIRED",
            "anomaly_score": round(score, 6),
            "anomaly_threshold": round(threshold, 6),
            "model_name": anomaly_result.get("model", "UCF-Crime MIL"),
            "status": "PENDING_REVIEW", "requires_human_review": True,
        }
        self.alerts.append(alert)
        return alert

    def attach_vit_features(self, alerts, feature_track_keys, feature_dimensions=768):
        available = set()
        for track_key in feature_track_keys:
            if isinstance(track_key, (tuple, list)) and len(track_key) == 2:
                available.add((str(track_key[0]), int(track_key[1])))
            else:
                # Backward compatibility: a bare track ID represents a person track.
                available.add(("person", int(track_key)))

        for alert in alerts:
            raw_track_id = alert.get("track_id")
            if raw_track_id is None:
                continue
            object_class = str(alert.get("object_class") or "person")
            has_features = (object_class, int(raw_track_id)) in available
            alert["vit_features_available"] = has_features
            alert["vit_feature_dimensions"] = feature_dimensions if has_features else None
            alert["visual_verification_status"] = (
                "FEATURES_EXTRACTED_HUMAN_REVIEW_REQUIRED"
                if has_features else "FEATURES_UNAVAILABLE_HUMAN_REVIEW_REQUIRED"
            )
            if has_features and "VIT_FEATURES_AVAILABLE" not in alert["evidence"]:
                alert["evidence"].append("VIT_FEATURES_AVAILABLE")
        return alerts
