
import json
import requests
from pathlib import Path

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent

JSON_FILE = PROJECT_ROOT / "evidence" / "managed_alerts.json"

API_URL = "http://127.0.0.1:8000/api/ai/ingest/"

def send_alerts():

    if not JSON_FILE.exists():
        print("ERROR: managed_alerts.json not found.")
        return

    with open(JSON_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    alerts = data.get("alerts", [])
    generated_at = data.get("generated_at")

    print(f"Total alerts found: {len(alerts)}")
    print("Connecting to Django backend...\n")

    success_count = 0
    duplicate_count = 0
    failed_count = 0

    for item in alerts:

        alert_id = item.get("alert_id")
        track_id = item.get("track_id")

        description = (
            f"AI-generated surveillance alert. "
            f"Occurrences: {item.get('occurrence_count', 1)}. "
            f"First video timestamp: "
            f"{item.get('first_seen_timestamp')} seconds. "
            f"Last video timestamp: "
            f"{item.get('last_seen_timestamp')} seconds. "
            f"Evidence: {', '.join(item.get('evidence', []))}. "
            f"ViT features available: "
            f"{item.get('vit_features_available', False)}. "
            f"Review status: {item.get('status', 'PENDING_REVIEW')}. "
            f"Notification status: "
            f"{item.get('notification_status', 'QUEUED')}."
        )

        payload = {
            "alert_code": alert_id,
            "camera": None,
            "person_track_id": track_id,
            "incident_type": item.get("incident_type"),
            "severity": item.get("severity"),
            "description": description,
            "occurred_at": generated_at
        }

        try:
            response = requests.post(
                API_URL,
                json=payload,
                timeout=15
            )

            if response.status_code == 201:
                success_count += 1
                print(f"[SUCCESS] {alert_id} uploaded")

            elif response.status_code == 200:
                duplicate_count += 1
                print(f"[DUPLICATE] {alert_id} already exists")

            else:
                failed_count += 1
                print(f"[FAILED] {alert_id}")
                print(response.status_code, response.text)

        except requests.RequestException as error:
            failed_count += 1
            print(f"[ERROR] {alert_id}: {error}")

    print("\n========== UPLOAD SUMMARY ==========")
    print(f"Successful uploads : {success_count}")
    print(f"Duplicates         : {duplicate_count}")
    print(f"Failed uploads     : {failed_count}")
    print("===================================")


if __name__ == "__main__":
    send_alerts()
