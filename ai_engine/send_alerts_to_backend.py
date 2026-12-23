import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

JSON_FILE = PROJECT_ROOT / "evidence" / "managed_alerts.json"
API_URL = os.getenv("DJANGO_AI_INGEST_URL", "http://127.0.0.1:8001/api/ai/ingest/")
API_TOKEN = os.getenv("DJANGO_AI_API_TOKEN", "")


def send_alerts():
    if not JSON_FILE.exists():
        raise FileNotFoundError(f"Managed alert file not found: {JSON_FILE}")
    if not API_TOKEN:
        raise RuntimeError("DJANGO_AI_API_TOKEN is missing. Configure the project-root .env file.")

    with JSON_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    alerts = data.get("alerts", [])
    generated_at = data.get("generated_at")
    headers = {"Authorization": f"Bearer {API_TOKEN}"}

    success = duplicates = failed = 0
    for item in alerts:
        incident_type = item.get("incident_type")
        if incident_type == "SUDDEN_MOVEMENT":
            incident_type = "POSSIBLE_FALL_CANDIDATE"

        description = (
            "AI-generated surveillance incident candidate. "
            f"Occurrences: {item.get('occurrence_count', 1)}. "
            f"First video timestamp: {item.get('first_seen_timestamp')} seconds. "
            f"Last video timestamp: {item.get('last_seen_timestamp')} seconds. "
            f"Evidence: {', '.join(item.get('evidence', []))}. "
            f"ViT feature vector available: {item.get('vit_features_available', False)}. "
            "ViT output is an embedding, not an incident classification. Human review is required."
        )
        payload = {
            "alert_code": str(item.get("alert_id")),
            "camera": None,
            "person_track_id": item.get("track_id"),
            "incident_type": incident_type,
            "severity": item.get("severity", "MEDIUM"),
            "description": description,
            "occurred_at": generated_at,
        }

        try:
            response = requests.post(
                API_URL, json=payload, headers=headers, timeout=(5, 20)
            )
            if response.status_code == 201:
                success += 1
                print(f"[UPLOADED] {payload['alert_code']}")
            elif response.status_code == 200:
                duplicates += 1
                print(f"[DUPLICATE] {payload['alert_code']}")
            else:
                failed += 1
                print(
                    f"[FAILED] {payload['alert_code']} "
                    f"({response.status_code}): {response.text[:300]}"
                )
        except requests.RequestException as exc:
            failed += 1
            print(f"[ERROR] {payload['alert_code']}: {exc}")

    print(f"\nUploaded: {success} | Duplicates: {duplicates} | Failed: {failed}")


if __name__ == "__main__":
    send_alerts()
