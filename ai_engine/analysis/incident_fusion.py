
from pathlib import Path
import csv
import json
from datetime import datetime, timezone

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = BASE_DIR / "evidence"

TEMPORAL_FILE = EVIDENCE_DIR / "temporal_analysis.csv"
SPATIAL_FILE = EVIDENCE_DIR / "spatial_events.csv"
VIT_FILE = EVIDENCE_DIR / "vit_features.npz"

OUTPUT_CSV = EVIDENCE_DIR / "incident_alerts.csv"
OUTPUT_JSON = EVIDENCE_DIR / "incident_alerts.json"


class IncidentFusionEngine:

    def __init__(self):
        self.temporal_records = []
        self.spatial_events = []
        self.vit_track_ids = set()
        self.alerts = []

    def load_csv(self, file_path):

        if not file_path.exists():
            print(f"Warning: Missing file: {file_path.name}")
            return []

        with open(file_path, "r", newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def load_inputs(self):

        print("Loading temporal analysis...")
        self.temporal_records = self.load_csv(TEMPORAL_FILE)

        print("Loading spatial events...")
        self.spatial_events = self.load_csv(SPATIAL_FILE)

        print("Loading ViT features...")

        if VIT_FILE.exists():
            data = np.load(VIT_FILE)

            self.vit_track_ids = set(
                data["track_ids"].astype(int).tolist()
            )

            print(
                f"ViT feature records: "
                f"{len(data['track_ids'])}"
            )
        else:
            print("ViT feature file not found. Continuing without it.")

        print("\nInput loading completed.")

    def generate_alert(
        self,
        track_id,
        timestamp,
        incident_type,
        evidence,
        vit_available
    ):

        alert = {
            "alert_id": len(self.alerts) + 1,
            "track_id": int(track_id),
            "timestamp": round(float(timestamp), 3),
            "incident_type": incident_type,
            "severity": (
                "HIGH"
                if incident_type == "RESTRICTED_AREA_ENTRY"
                else "MEDIUM"
            ),
            "evidence": evidence,
            "vit_features_available": bool(vit_available),
            "status": "PENDING_REVIEW"
        }

        self.alerts.append(alert)

    def fuse_events(self):

        print("\nStarting incident fusion...")

        # Select sudden movement records.
        sudden_movements = []

        for record in self.temporal_records:

            if record.get("movement") == "SUDDEN_MOVEMENT":

                sudden_movements.append({
                    "track_id": int(record["track_id"]),
                    "timestamp": float(record["timestamp"])
                })

        used_sudden_events = set()

        # Process restricted-area entries.
        for index, event in enumerate(self.spatial_events):

            track_id = int(event["track_id"])
            timestamp = float(event["timestamp"])

            evidence = ["RESTRICTED_AREA_ENTRY"]
            incident_type = "RESTRICTED_AREA_ENTRY"

            # Find sudden movement for the same person
            # within five seconds of the entry event.
            matching_movement = None

            for movement_index, movement in enumerate(sudden_movements):

                if movement_index in used_sudden_events:
                    continue

                same_person = movement["track_id"] == track_id

                close_in_time = (
                    abs(movement["timestamp"] - timestamp) <= 5.0
                )

                if same_person and close_in_time:
                    matching_movement = movement_index
                    break

            if matching_movement is not None:

                used_sudden_events.add(matching_movement)

                evidence.append("SUDDEN_MOVEMENT")
                incident_type = "MULTIPLE_SIGNALS"

            vit_available = track_id in self.vit_track_ids

            if vit_available:
                evidence.append("VIT_FEATURES_AVAILABLE")

            self.generate_alert(
                track_id=track_id,
                timestamp=timestamp,
                incident_type=incident_type,
                evidence=evidence,
                vit_available=vit_available
            )

        # Generate alerts for sudden movements that were
        # not already combined with a spatial event.
        for index, movement in enumerate(sudden_movements):

            if index in used_sudden_events:
                continue

            track_id = movement["track_id"]

            evidence = ["SUDDEN_MOVEMENT"]

            vit_available = track_id in self.vit_track_ids

            if vit_available:
                evidence.append("VIT_FEATURES_AVAILABLE")

            self.generate_alert(
                track_id=track_id,
                timestamp=movement["timestamp"],
                incident_type="SUDDEN_MOVEMENT",
                evidence=evidence,
                vit_available=vit_available
            )

        print("Incident fusion completed.")

    def save_results(self):

        # Save CSV
        fieldnames = [
            "alert_id",
            "track_id",
            "timestamp",
            "incident_type",
            "severity",
            "evidence",
            "vit_features_available",
            "status"
        ]

        with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for alert in self.alerts:

                row = alert.copy()
                row["evidence"] = ", ".join(row["evidence"])

                writer.writerow(row)

        # Save JSON
        output = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_alerts": len(self.alerts),
            "alerts": self.alerts
        }

        with open(
            OUTPUT_JSON,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(output, file, indent=4)

        print(f"\nCSV saved: {OUTPUT_CSV}")
        print(f"JSON saved: {OUTPUT_JSON}")

    def run(self):

        self.load_inputs()
        self.fuse_events()
        self.save_results()

        print("\n========== FUSION RESULTS ==========")
        print(f"Temporal records: {len(self.temporal_records)}")
        print(f"Spatial events: {len(self.spatial_events)}")
        print(f"ViT tracked IDs: {len(self.vit_track_ids)}")
        print(f"Generated alerts: {len(self.alerts)}")
        print("===================================")

        for alert in self.alerts[:10]:
            print(
                f"Alert {alert['alert_id']} | "
                f"ID {alert['track_id']} | "
                f"{alert['incident_type']} | "
                f"{alert['severity']}"
            )


if __name__ == "__main__":

    engine = IncidentFusionEngine()
    engine.run()
