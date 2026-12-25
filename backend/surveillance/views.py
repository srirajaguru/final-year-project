import hmac
import os

from django.db import DatabaseError, IntegrityError, connection, transaction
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
    database_status = "connected"
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
    except DatabaseError:
        database_status = "disconnected"

    return Response({
        "status": "healthy" if database_status == "connected" else "degraded",
        "message": "Smart CCTV backend is running",
        "database": {
            "status": database_status,
            "engine": connection.vendor,
        },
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
                incident_type=data["incident_type"],
                severity=data["severity"],
                description=data.get("description", ""),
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
