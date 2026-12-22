
from pathlib import Path
import json
import csv
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = BASE_DIR / "evidence"

INPUT_FILE = EVIDENCE_DIR / "incident_alerts.json"
OUTPUT_JSON = EVIDENCE_DIR / "managed_alerts.json"
OUTPUT_CSV = EVIDENCE_DIR / "managed_alerts.csv"

# Repeated alerts of the same type for the same person
# within this time window are grouped together.
DEDUPLICATION_WINDOW_SECONDS = 30


class AlertManager:

    def __init__(self):
        self.alerts = []
        self.managed_alerts = []

    def load_alerts(self):

        if not INPUT_FILE.exists():
            raise FileNotFoundError(
                f"Incident alert file not found: {INPUT_FILE}"
            )

        with open(INPUT_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.alerts = data.get("alerts", [])

        print(f"Loaded alerts: {len(self.alerts)}")

    def process_alerts(self):

        print("\nProcessing and grouping alerts...")

        # Sort chronologically
        sorted_alerts = sorted(
            self.alerts,
            key=lambda item: float(item.get("timestamp", 0))
        )

        grouped = {}

        for alert in sorted_alerts:

            track_id = int(alert["track_id"])
            incident_type = alert["incident_type"]
            timestamp = float(alert["timestamp"])

            key = (track_id, incident_type)

            previous = grouped.get(key)

            if previous is not None:

                time_difference = (
                    timestamp - previous["last_seen_timestamp"]
                )

                if time_difference <= DEDUPLICATION_WINDOW_SECONDS:

                    previous["last_seen_timestamp"] = timestamp
                    previous["occurrence_count"] += 1

                    # Combine unique evidence
                    for evidence in alert.get("evidence", []):
                        if evidence not in previous["evidence"]:
                            previous["evidence"].append(evidence)

                    previous["vit_features_available"] = (
                        previous["vit_features_available"]
                        or alert.get("vit_features_available", False)
                    )

                    continue

            # Create a new managed alert
            managed = {
                "alert_id": len(grouped) + 1,
                "track_id": track_id,
                "incident_type": incident_type,
                "severity": alert.get("severity", "MEDIUM"),
                "first_seen_timestamp": timestamp,
                "last_seen_timestamp": timestamp,
                "occurrence_count": 1,
                "evidence": list(alert.get("evidence", [])),
                "vit_features_available": alert.get(
                    "vit_features_available", False
                ),
                "status": "PENDING_REVIEW",
                "notification_status": "QUEUED"
            }

            grouped[key] = managed

        self.managed_alerts = sorted(
            grouped.values(),
            key=lambda item: item["first_seen_timestamp"]
        )

        # Assign sequential IDs after grouping
        for index, alert in enumerate(self.managed_alerts, start=1):
            alert["alert_id"] = f"ALERT-{index:05d}"

        print("Alert grouping completed.")

    def save_alerts(self):

        output = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_source_alerts": len(self.alerts),
            "total_managed_alerts": len(self.managed_alerts),
            "deduplication_window_seconds":
                DEDUPLICATION_WINDOW_SECONDS,
            "alerts": self.managed_alerts
        }

        with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=4)

        fieldnames = [
            "alert_id",
            "track_id",
            "incident_type",
            "severity",
            "first_seen_timestamp",
            "last_seen_timestamp",
            "occurrence_count",
            "evidence",
            "vit_features_available",
            "status",
            "notification_status"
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

            for alert in self.managed_alerts:

                row = alert.copy()
                row["evidence"] = ", ".join(row["evidence"])

                writer.writerow(row)

        print(f"\nManaged JSON: {OUTPUT_JSON}")
        print(f"Managed CSV: {OUTPUT_CSV}")

    def run(self):

        self.load_alerts()
        self.process_alerts()
        self.save_alerts()

        print("\n========== ALERT MANAGER RESULTS ==========")
        print(f"Original alerts: {len(self.alerts)}")
        print(f"Managed alerts: {len(self.managed_alerts)}")
        print(
            f"Grouped alerts: "
            f"{len(self.alerts) - len(self.managed_alerts)}"
        )
        print("===========================================")

        for alert in self.managed_alerts[:10]:

            print(
                f"{alert['alert_id']} | "
                f"Person ID: {alert['track_id']} | "
                f"{alert['incident_type']} | "
                f"Occurrences: {alert['occurrence_count']}"
            )


if __name__ == "__main__":

    manager = AlertManager()
    manager.run()
