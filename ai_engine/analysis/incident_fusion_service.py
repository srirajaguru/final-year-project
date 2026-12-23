
from datetime import datetime, timezone
import uuid

class IncidentFusionService:

    def __init__(self, time_window=5.0):

        self.time_window = time_window
        self.alerts = []

        self.run_id = uuid.uuid4().hex[:12]

    def generate_alert(
        self,
        track_id,
        timestamp,
        incident_type,
        evidence,
        vit_available
    ):

        severity = (
            "HIGH"
            if incident_type == "RESTRICTED_AREA_ENTRY"
            else "MEDIUM"
        )

        alert = {
            "alert_id": (
    f"AI-{self.run_id}-{len(self.alerts) + 1:05d}"
),
            "track_id": int(track_id),
            "timestamp": round(float(timestamp), 3),
            "incident_type": incident_type,
            "severity": severity,
            "evidence": evidence,
            "vit_features_available": bool(vit_available),
            "status": "PENDING_REVIEW",
            "requires_human_review": True
        }

        self.alerts.append(alert)

    def fuse_events(
        self,
        spatial_events,
        sudden_movement_events,
        vit_track_ids
    ):

        self.alerts = []

        used_movements = set()

        # Process restricted-area entries
        for spatial_event in spatial_events:

            track_id = int(spatial_event["track_id"])
            timestamp = float(spatial_event["timestamp"])

            evidence = ["RESTRICTED_AREA_ENTRY"]

            matching_movement = None

            # Find sudden movement belonging to the same person
            # within the configured time window.
            for index, movement in enumerate(
                sudden_movement_events
            ):

                if index in used_movements:
                    continue

                same_person = (
                    int(movement["track_id"]) == track_id
                )

                close_in_time = (
                    abs(
                        float(movement["timestamp"]) - timestamp
                    ) <= self.time_window
                )

                if same_person and close_in_time:

                    matching_movement = index
                    break

            incident_type = "RESTRICTED_AREA_ENTRY"

            if matching_movement is not None:

                used_movements.add(matching_movement)

                evidence.append("SUDDEN_MOVEMENT")

                incident_type = "MULTIPLE_SIGNALS"

            # ViT availability is metadata only.
            # It does not prove an incident.
            vit_available = track_id in vit_track_ids

            self.generate_alert(
                track_id=track_id,
                timestamp=timestamp,
                incident_type=incident_type,
                evidence=evidence,
                vit_available=vit_available
            )

        # Process unmatched sudden movement events.
        for index, movement in enumerate(
            sudden_movement_events
        ):

            if index in used_movements:
                continue

            track_id = int(movement["track_id"])

            vit_available = track_id in vit_track_ids

            self.generate_alert(
                track_id=track_id,
                timestamp=movement["timestamp"],
                incident_type="FALL_DETECTION",
                evidence=[
                    "SUDDEN_MOVEMENT",
                    "POSSIBLE_FALL_CANDIDATE"
                ],
                vit_available=vit_available
            )

        return {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "total_alerts": len(self.alerts),

            "alerts": self.alerts
        }
