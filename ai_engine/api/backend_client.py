
import requests
from datetime import datetime, timezone

DJANGO_API_URL = "http://127.0.0.1:8001/api/ai/ingest/"


def upload_alerts(alerts):

    success_count = 0
    duplicate_count = 0
    failed_count = 0

    results = []

    for item in alerts:

        evidence = item.get("evidence", [])

        description = (
            "AI-generated surveillance incident candidate. "
            f"Video timestamp: {item.get('timestamp')} seconds. "
            f"Evidence: {', '.join(evidence)}. "
            f"ViT features available: "
            f"{item.get('vit_features_available', False)}. "
            f"Review required: "
            f"{item.get('requires_human_review', True)}."
        )

        payload = {
            "alert_code": item["alert_id"],
            "camera": None,
            "person_track_id": item.get("track_id"),
            "incident_type": item["incident_type"],
            "severity": item["severity"],
            "description": description,
            "occurred_at": datetime.now(timezone.utc).isoformat()
        }

        try:

            response = requests.post(
                DJANGO_API_URL,
                json=payload,
                timeout=15
            )

            if response.status_code == 201:

                success_count += 1
                results.append({
                    "alert_code": item["alert_id"],
                    "status": "uploaded"
                })

            elif response.status_code == 200:

                duplicate_count += 1
                results.append({
                    "alert_code": item["alert_id"],
                    "status": "duplicate"
                })

            else:

                failed_count += 1
                results.append({
                    "alert_code": item["alert_id"],
                    "status": "failed",
                    "error": response.text[:500]
                })

        except requests.RequestException as error:

            failed_count += 1

            results.append({
                "alert_code": item["alert_id"],
                "status": "failed",
                "error": str(error)
            })

    return {
        "total_alerts": len(alerts),
        "uploaded": success_count,
        "duplicates": duplicate_count,
        "failed": failed_count,
        "results": results
    }
