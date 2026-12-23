from rest_framework import serializers
from .models import Camera, Incident, Alert


class CameraSerializer(serializers.ModelSerializer):
    class Meta:
        model = Camera
        fields = '__all__'


class IncidentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Incident
        fields = '__all__'


class AlertSerializer(serializers.ModelSerializer):
    class Meta:
        model = Alert
        fields = '__all__'

class AIAlertIngestSerializer(serializers.Serializer):

    alert_code = serializers.CharField(max_length=50)

    camera = serializers.PrimaryKeyRelatedField(
        queryset=Camera.objects.all(),
        required=False,
        allow_null=True
    )

    person_track_id = serializers.IntegerField(
        required=False,
        allow_null=True
    )

    incident_type = serializers.ChoiceField(
        choices=Incident.INCIDENT_TYPES
    )

    severity = serializers.ChoiceField(
        choices=Incident.SEVERITY_LEVELS
    )

    description = serializers.CharField(
        required=False,
        allow_blank=True
    )

    occurred_at = serializers.DateTimeField()