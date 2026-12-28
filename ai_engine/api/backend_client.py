import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


DJANGO_API_URL = os.getenv(
    "DJANGO_AI_INGEST_URL",
    "http://127.0.0.1:8000/api/ai/ingest/",
)
DJANGO_AI_API_TOKEN = os.getenv("DJANGO_AI_API_TOKEN", "")


def upload_alerts(alerts, camera_id=None):
    uploaded = 0
    duplicates = 0
    failed = 0
    results = []

    headers = {}
    if DJANGO_AI_API_TOKEN:
        headers["Authorization"] = f"Bearer {DJANGO_AI_API_TOKEN}"

    if alerts and not DJANGO_AI_API_TOKEN:
        return {
            "total_alerts": len(alerts),
            "uploaded": 0,
            "duplicates": 0,
            "failed": len(alerts),
            "error": "DJANGO_AI_API_TOKEN is missing; configure the project-root .env file.",
            "results": [
                {"alert_code": item.get("alert_id"), "status": "failed",
                 "error": "Missing AI service token."}
                for item in alerts
            ],
        }

    for item in alerts:
        evidence = item.get("evidence", [])
        anomaly_details = ""
        if item.get("anomaly_score") is not None:
            anomaly_details = (
                " Video-level NORMAL-vs-ANOMALOUS model score: "
                f"{float(item['anomaly_score']):.4f}; "
                f"validation-selected threshold: {float(item.get('anomaly_threshold', 0.5)):.4f}. "
                "This is a general anomaly score, not a specific event or crime classification."
            )

        description = (
            "AI-generated surveillance incident candidate. "
            f"Video timestamp: {item.get('timestamp')} seconds. "
            f"Evidence: {', '.join(evidence)}. "
            f"ViT feature vector available: {item.get('vit_features_available', False)}. "
            "ViT output is a feature embedding, not an incident classification. "
            f"{anomaly_details}"
            "Human review is required."
        )
        payload = {
            "alert_code": item["alert_id"],
            "camera": camera_id,
            "person_track_id": (
                item.get("track_id") if item.get("object_class") == "person" else None
            ),
            "object_track_id": item.get("track_id"),
            "object_class": item.get("object_class") or "",
            "incident_type": item["incident_type"],
            "severity": item["severity"],
            "description": description,
            # FastAPI sends only the generated relative evidence route.
            "evidence_image_url": item.get("evidence_image_url", ""),
            # occurred_at is ingestion time; source video time is stored in description.
            "occurred_at": datetime.now(timezone.utc).isoformat(),
        }

        try:
            response = requests.post(
                DJANGO_API_URL,
                json=payload,
                headers=headers,
                timeout=(5, 20),
            )
            if response.status_code == 201:
                uploaded += 1
                state = "uploaded"
            elif response.status_code == 200:
                duplicates += 1
                state = "duplicate"
            else:
                failed += 1
                state = "failed"

            row = {"alert_code": item["alert_id"], "status": state}
            if state == "failed":
                row["http_status"] = response.status_code
                row["error"] = response.text[:500]
            results.append(row)
        except requests.RequestException as exc:
            failed += 1
            results.append({
                "alert_code": item["alert_id"],
                "status": "failed",
                "error": str(exc),
            })

    return {
        "total_alerts": len(alerts),
        "uploaded": uploaded,
        "duplicates": duplicates,
        "failed": failed,
        "results": results,
    }
