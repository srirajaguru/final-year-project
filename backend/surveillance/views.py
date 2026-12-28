import hmac
import json
import os
import re
from pathlib import PurePosixPath
from urllib.parse import quote

import requests
from django.conf import settings
from django.core import signing
from django.db import IntegrityError, transaction
from django.http import HttpResponse, JsonResponse, StreamingHttpResponse
from django.urls import reverse
from django.utils import timezone
from rest_framework import status, viewsets
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response

from .models import Alert, Camera, Incident
from .serializers import (
    AIAlertIngestSerializer,
    AlertSerializer,
    CameraSerializer,
    IncidentSerializer,
)


@api_view(["GET"])
@permission_classes([AllowAny])
def health_check(request):
    return Response({
        "status": "success",
        "message": "Smart CCTV backend is running",
        "timestamp": timezone.now().isoformat(),
    })


class CameraViewSet(viewsets.ModelViewSet):
    queryset = Camera.objects.all().order_by("-created_at")
    serializer_class = CameraSerializer
    permission_classes = [IsAuthenticated]


class IncidentViewSet(viewsets.ModelViewSet):
    queryset = Incident.objects.select_related("camera").all().order_by("-occurred_at")
    serializer_class = IncidentSerializer
    permission_classes = [IsAuthenticated]


class AlertViewSet(viewsets.ModelViewSet):
    queryset = Alert.objects.select_related("incident").all().order_by("-created_at")
    serializer_class = AlertSerializer
    permission_classes = [IsAuthenticated]


@api_view(["POST"])
@permission_classes([AllowAny])
def ingest_ai_alert(request):
    expected_token = os.getenv("DJANGO_AI_API_TOKEN", "")
    supplied_header = request.headers.get("Authorization", "")
    expected_header = f"Bearer {expected_token}"

    if not expected_token or not hmac.compare_digest(supplied_header, expected_header):
        return Response(
            {"detail": "Invalid or missing AI service credentials."},
            status=status.HTTP_401_UNAUTHORIZED,
        )

    serializer = AIAlertIngestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    data = serializer.validated_data

    try:
        with transaction.atomic():
            existing = Alert.objects.filter(alert_code=data["alert_code"]).first()
            if existing:
                return Response({
                    "status": "duplicate",
                    "message": "This alert has already been received.",
                    "alert_id": existing.id,
                }, status=status.HTTP_200_OK)

            incident = Incident.objects.create(
                camera=data.get("camera"),
                person_track_id=data.get("person_track_id"),
                object_track_id=data.get("object_track_id"),
                object_class=data.get("object_class", ""),
                incident_type=data["incident_type"],
                severity=data["severity"],
                description=data.get("description", ""),
                evidence_image_path=(
                    f"{match.group(1)}/evidence/{match.group(2)}"
                    if (match := re.fullmatch(
                        r"/analysis-jobs/([0-9a-f]{32})/evidence/(event_[0-9]{3}\.jpg)",
                        data.get("evidence_image_url", ""),
                    ))
                    else ""
                ),
                occurred_at=data["occurred_at"],
            )
            alert = Alert.objects.create(
                incident=incident,
                alert_code=data["alert_code"],
            )
    except IntegrityError:
        existing = Alert.objects.get(alert_code=data["alert_code"])
        return Response({
            "status": "duplicate",
            "message": "This alert has already been received.",
            "alert_id": existing.id,
        }, status=status.HTTP_200_OK)

    return Response({
        "status": "success",
        "message": "AI alert stored successfully.",
        "incident_id": incident.id,
        "alert_id": alert.id,
        "alert_code": alert.alert_code,
    }, status=status.HTTP_201_CREATED)


AI_VIDEO_MAX_BYTES = 100 * 1024 * 1024
AI_ANALYSIS_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
AI_EVIDENCE_FILENAME_PATTERN = re.compile(r"^event_[0-9]{3}\.jpg$")
AI_JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _artifact_signer():
    return signing.TimestampSigner(salt="smart-cctv-analysis-artifacts")


def _signed_artifact_url(analysis_id, kind, filename=None):
    """Create a time-limited Django URL so media elements need no Basic Auth header."""
    if not AI_ANALYSIS_ID_PATTERN.fullmatch(str(analysis_id)):
        return None

    signed_value = f"{analysis_id}:{kind}"
    if kind == "evidence":
        if not filename or not AI_EVIDENCE_FILENAME_PATTERN.fullmatch(filename):
            return None
        signed_value += f":{filename}"

    token = quote(_artifact_signer().sign(signed_value), safe="")
    if kind == "video":
        route = reverse("ai-analysis-video", kwargs={"analysis_id": analysis_id})
    elif kind == "report":
        route = reverse("ai-analysis-report", kwargs={"analysis_id": analysis_id})
    elif kind == "evidence":
        route = reverse(
            "ai-analysis-evidence",
            kwargs={"analysis_id": analysis_id, "filename": filename},
        )
    else:
        return None
    return f"{route}?token={token}"


def _rewrite_artifact_links(payload):
    """Replace FastAPI URLs with signed same-origin Django proxy URLs."""
    if not isinstance(payload, dict):
        return payload

    nested_payloads = [
        value for value in (payload.get("results"), payload.get("result"))
        if isinstance(value, dict)
    ]
    containers = [payload.get("artifacts")]
    containers.extend(item.get("artifacts") for item in nested_payloads)

    for artifacts in containers:
        if not isinstance(artifacts, dict):
            continue
        analysis_id = artifacts.get("analysis_id")
        if not analysis_id:
            continue
        artifacts["annotated_video_url"] = _signed_artifact_url(
            analysis_id, "video"
        )
        artifacts["report_url"] = _signed_artifact_url(
            analysis_id, "report"
        )
        for evidence in artifacts.get("evidence_images", []):
            if isinstance(evidence, dict):
                evidence["url"] = _signed_artifact_url(
                    analysis_id,
                    "evidence",
                    PurePosixPath(str(evidence.get("url", ""))).name,
                )

    artifact_candidates = [
        item for item in containers if isinstance(item, dict)
    ]
    analysis_id = next(
        (item.get("analysis_id") for item in artifact_candidates if item.get("analysis_id")),
        None,
    )
    # The upload response nests results under "results"; the saved report stores
    # the processor result at its root. Support both representations.
    fusion_candidates = [payload.get("incident_fusion")]
    fusion_candidates.extend(
        item.get("incident_fusion") for item in nested_payloads
    )
    if analysis_id:
        for incident_fusion in fusion_candidates:
            if not isinstance(incident_fusion, dict):
                continue
            for alert in incident_fusion.get("alerts", []):
                if not isinstance(alert, dict) or not alert.get("evidence_image_url"):
                    continue
                filename = PurePosixPath(str(alert["evidence_image_url"])).name
                alert["evidence_image_url"] = _signed_artifact_url(
                    analysis_id, "evidence", filename
                )
    return payload


def _valid_artifact_token(request, analysis_id, kind, filename=None):
    token = request.GET.get("token", "")
    expected = f"{analysis_id}:{kind}"
    if kind == "evidence":
        expected += f":{filename}"
    if not token or not AI_ANALYSIS_ID_PATTERN.fullmatch(str(analysis_id)):
        return False
    try:
        supplied = _artifact_signer().unsign(
            token,
            max_age=getattr(settings, "AI_ARTIFACT_URL_MAX_AGE_SECONDS", 3600),
        )
    except signing.BadSignature:
        return False
    return hmac.compare_digest(supplied, expected)


def _ai_engine_url(path):
    base_url = getattr(
        settings, "AI_ENGINE_BASE_URL", "http://127.0.0.1:8001"
    ).rstrip("/")
    return f"{base_url}{path}"


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def process_video_proxy(request):
    """Authenticated React -> Django -> FastAPI video-processing proxy."""
    uploaded_file = request.FILES.get("file")
    if uploaded_file is None:
        return Response(
            {"detail": "Select a video file using the 'file' field."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    if uploaded_file.size <= 0:
        return Response(
            {"detail": "Uploaded video is empty."},
            status=status.HTTP_400_BAD_REQUEST,
        )
    if uploaded_file.size > AI_VIDEO_MAX_BYTES:
        return Response(
            {"detail": "Video exceeds the 100 MB limit."},
            status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )

    forward_data = {}
    raw_camera_id = request.data.get("camera_id")
    if raw_camera_id not in (None, ""):
        try:
            camera = Camera.objects.get(pk=int(raw_camera_id), is_active=True)
        except (TypeError, ValueError, Camera.DoesNotExist):
            return Response(
                {"detail": "Select an existing active camera."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        forward_data = {
            "camera_id": str(camera.pk),
            "zone_coordinates": json.dumps(camera.restricted_zone),
        }

    try:
        uploaded_file.seek(0)
        timeout = int(getattr(settings, "AI_ENGINE_UPLOAD_TIMEOUT_SECONDS", 180))
        upstream = requests.post(
            _ai_engine_url("/process-video/"),
            data=forward_data,
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file,
                    uploaded_file.content_type or "application/octet-stream",
                )
            },
            timeout=(10, timeout),
        )
    except requests.Timeout:
        return Response(
            {"detail": "The AI processing service timed out. Check the video and try again."},
            status=status.HTTP_504_GATEWAY_TIMEOUT,
        )
    except requests.RequestException as exc:
        return Response(
            {
                "detail": "Django could not connect to the AI processing service.",
                "ai_engine_url": _ai_engine_url("/"),
                "error": str(exc),
            },
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    try:
        payload = upstream.json()
    except ValueError:
        return Response(
            {
                "detail": "The AI processing service returned an invalid response.",
                "upstream_status": upstream.status_code,
                "upstream_body": upstream.text[:500],
            },
            status=status.HTTP_502_BAD_GATEWAY,
        )

    if upstream.ok and isinstance(payload, dict):
        _rewrite_artifact_links(payload)
    return Response(payload, status=upstream.status_code)



@api_view(["GET"])
@permission_classes([IsAuthenticated])
def proxy_video_job(request, job_id):
    """Authenticated React -> Django -> FastAPI job-status proxy."""
    if not AI_JOB_ID_PATTERN.fullmatch(str(job_id)):
        return Response(
            {"detail": "Video job not found."},
            status=status.HTTP_404_NOT_FOUND,
        )

    try:
        upstream = requests.get(
            _ai_engine_url(f"/jobs/{job_id}"),
            timeout=(5, 15),
        )
    except requests.RequestException as exc:
        return Response(
            {
                "detail": "Django could not retrieve the AI job status.",
                "error": str(exc),
            },
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    try:
        payload = upstream.json()
    except ValueError:
        return Response(
            {
                "detail": "The AI processing service returned an invalid job response.",
                "upstream_status": upstream.status_code,
                "upstream_body": upstream.text[:500],
            },
            status=status.HTTP_502_BAD_GATEWAY,
        )

    if upstream.ok and isinstance(payload, dict):
        _rewrite_artifact_links(payload)
    return Response(payload, status=upstream.status_code)


def _proxy_artifact_response(request, analysis_id, kind, filename=None):
    """Proxy a signed artifact URL from FastAPI without exposing FastAPI to React."""
    if kind == "evidence" and (
        not filename or not AI_EVIDENCE_FILENAME_PATTERN.fullmatch(filename)
    ):
        return HttpResponse("Not found", status=404)

    if not _valid_artifact_token(request, analysis_id, kind, filename):
        return HttpResponse("Artifact link is invalid or expired.", status=403)

    if kind == "video":
        upstream_path = f"/analysis-jobs/{analysis_id}/video"
    elif kind == "report":
        upstream_path = f"/analysis-jobs/{analysis_id}/report"
    else:
        upstream_path = (
            f"/analysis-jobs/{analysis_id}/evidence/{quote(filename, safe='')}"
        )

    headers = {}
    range_header = request.headers.get("Range")
    if range_header and kind == "video":
        headers["Range"] = range_header

    try:
        upstream = requests.get(
            _ai_engine_url(upstream_path),
            headers=headers,
            stream=(kind != "report"),
            timeout=(5, 60),
        )
    except requests.RequestException:
        return HttpResponse(
            "Django could not retrieve the requested AI artifact.",
            status=502,
        )

    if kind == "report":
        try:
            payload = upstream.json()
        except ValueError:
            body = upstream.content
            response = HttpResponse(
                body,
                status=upstream.status_code,
                content_type=upstream.headers.get(
                    "Content-Type", "application/json"
                ),
            )
            upstream.close()
            return response

        upstream_status = upstream.status_code
        upstream.close()
        if upstream_status >= 400:
            return JsonResponse(payload, status=upstream_status, safe=isinstance(payload, dict))
        _rewrite_artifact_links(payload)
        return JsonResponse(payload, status=upstream_status, safe=isinstance(payload, dict))

    if upstream.status_code >= 400:
        body = upstream.content
        response = HttpResponse(
            body,
            status=upstream.status_code,
            content_type=upstream.headers.get("Content-Type", "text/plain"),
        )
        upstream.close()
        return response

    def stream_content():
        try:
            for chunk in upstream.iter_content(chunk_size=64 * 1024):
                if chunk:
                    yield chunk
        finally:
            upstream.close()

    response = StreamingHttpResponse(
        stream_content(),
        status=upstream.status_code,
        content_type=upstream.headers.get(
            "Content-Type",
            "video/mp4" if kind == "video" else "image/jpeg",
        ),
    )
    response["Cache-Control"] = "private, no-store"
    response["Content-Disposition"] = "inline"
    for header_name in (
        "Content-Length",
        "Content-Range",
        "Accept-Ranges",
        "ETag",
        "Last-Modified",
    ):
        if header_name in upstream.headers:
            response[header_name] = upstream.headers[header_name]
    return response


def proxy_analysis_video(request, analysis_id):
    return _proxy_artifact_response(request, analysis_id, "video")


def proxy_analysis_report(request, analysis_id):
    return _proxy_artifact_response(request, analysis_id, "report")


def proxy_analysis_evidence(request, analysis_id, filename):
    return _proxy_artifact_response(
        request, analysis_id, "evidence", filename
    )
