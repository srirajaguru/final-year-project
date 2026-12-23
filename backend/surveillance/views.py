from rest_framework import viewsets
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework.permissions import AllowAny
from django.utils import timezone

from .models import Camera, Incident, Alert
from .serializers import (
    CameraSerializer,
    IncidentSerializer,
    AlertSerializer
)


@api_view(['GET'])
def health_check(request):
    return Response({
        "status": "success",
        "message": "Smart CCTV backend is running",
        "timestamp": timezone.now().isoformat()
    })


class CameraViewSet(viewsets.ModelViewSet):
    queryset = Camera.objects.all().order_by('-created_at')
    serializer_class = CameraSerializer
    permission_classes = [AllowAny]


class IncidentViewSet(viewsets.ModelViewSet):
    queryset = Incident.objects.all().order_by('-occurred_at')
    serializer_class = IncidentSerializer
    permission_classes = [AllowAny]


class AlertViewSet(viewsets.ModelViewSet):
    queryset = Alert.objects.all().order_by('-created_at')
    serializer_class = AlertSerializer
    permission_classes = [AllowAny]

from django.db import transaction
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from .serializers import AIAlertIngestSerializer


@api_view(['POST'])
@transaction.atomic
def ingest_ai_alert(request):

    serializer = AIAlertIngestSerializer(data=request.data)

    if not serializer.is_valid():
        return Response(
            serializer.errors,
            status=status.HTTP_400_BAD_REQUEST
        )

    data = serializer.validated_data

    # Prevent duplicate alert creation
    existing_alert = Alert.objects.filter(
        alert_code=data['alert_code']
    ).first()

    if existing_alert:
        return Response({
            "status": "duplicate",
            "message": "This alert has already been received.",
            "alert_id": existing_alert.id
        }, status=status.HTTP_200_OK)

    incident = Incident.objects.create(
        camera=data.get('camera'),
        person_track_id=data.get('person_track_id'),
        incident_type=data['incident_type'],
        severity=data['severity'],
        description=data.get('description', ''),
        occurred_at=data['occurred_at']
    )

    alert = Alert.objects.create(
        incident=incident,
        alert_code=data['alert_code']
    )

    return Response({
        "status": "success",
        "message": "AI alert stored successfully.",
        "incident_id": incident.id,
        "alert_id": alert.id,
        "alert_code": alert.alert_code
    }, status=status.HTTP_201_CREATED)