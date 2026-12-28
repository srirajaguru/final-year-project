from django.db import models


def default_restricted_zone():
    """Example normalized polygon; calibrate it for the individual camera view."""
    return [[0.60, 0.30], [0.95, 0.30], [0.95, 0.90], [0.60, 0.90]]


class Camera(models.Model):
    CAMERA_TYPES = [
        ("WEBCAM", "Webcam"),
        ("IP_CAMERA", "IP Camera"),
        ("VIDEO_FILE", "Video File"),
    ]
    name = models.CharField(max_length=100)
    camera_type = models.CharField(max_length=20, choices=CAMERA_TYPES, default="IP_CAMERA")
    stream_url = models.CharField(max_length=500, blank=True, null=True)
    location = models.CharField(max_length=200, blank=True)
    restricted_zone = models.JSONField(default=default_restricted_zone, blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


class Incident(models.Model):
    INCIDENT_TYPES = [
        ("RESTRICTED_AREA_ENTRY", "Restricted Area Entry"),
        ("SUDDEN_MOVEMENT_ANOMALY", "Sudden Movement Anomaly"),
        ("LOITERING", "Loitering"),
        ("CROWD_ANOMALY", "Crowd Anomaly"),
        ("VEHICLE_ANOMALY", "Vehicle Anomaly"),
        ("VEHICLE_ZONE_ENTRY", "Vehicle Restricted-Zone Entry"),
        ("OBJECT_ZONE_ENTRY", "Tracked Object Restricted-Zone Entry"),
        ("OBJECT_MOTION_ANOMALY", "Tracked Object Motion Anomaly"),
        ("POSSIBLE_VIOLENCE", "Possible Violence"),
        ("GENERAL_ANOMALY", "General Anomaly"),
        ("MULTIPLE_SIGNALS", "Multiple Signals"),
        # Legacy choices retained so previously stored records remain valid.
        ("POSSIBLE_FALL_CANDIDATE", "Legacy: Possible Fall Candidate"),
        ("FALL_DETECTION", "Legacy: Fall Detection"),
        ("VIOLENCE", "Legacy: Violence"),
        # UCF-Crime event classes supported by the planned learned event head.
        ("ABUSE", "Abuse"),
        ("ARREST", "Arrest"),
        ("ARSON", "Arson"),
        ("ASSAULT", "Assault"),
        ("BURGLARY", "Burglary"),
        ("EXPLOSION", "Explosion"),
        ("FIGHTING", "Fighting"),
        ("ROAD_ACCIDENT", "Road Accident"),
        ("ROBBERY", "Robbery"),
        ("SHOOTING", "Shooting"),
        ("SHOPLIFTING", "Shoplifting"),
        ("STEALING", "Stealing"),
        ("VANDALISM", "Vandalism"),
    ]
    SEVERITY_LEVELS = [
        ("LOW", "Low"),
        ("MEDIUM", "Medium"),
        ("HIGH", "High"),
        ("CRITICAL", "Critical"),
    ]
    camera = models.ForeignKey(
        Camera, on_delete=models.SET_NULL, null=True, blank=True,
        related_name="incidents",
    )
    # Retained for compatibility with existing records and API clients.
    person_track_id = models.IntegerField(null=True, blank=True)
    object_track_id = models.IntegerField(null=True, blank=True)
    object_class = models.CharField(max_length=50, blank=True, default="")
    incident_type = models.CharField(max_length=50, choices=INCIDENT_TYPES)
    severity = models.CharField(max_length=20, choices=SEVERITY_LEVELS, default="MEDIUM")
    description = models.TextField(blank=True)
    # Relative path inside the local FastAPI analysis-artifact store.
    evidence_image_path = models.CharField(max_length=255, blank=True, default="")
    occurred_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.incident_type} - {self.severity}"


class Alert(models.Model):
    ALERT_STATUS = [
        ("NEW", "New"),
        ("ACKNOWLEDGED", "Acknowledged"),
        ("RESOLVED", "Resolved"),
    ]
    incident = models.ForeignKey(Incident, on_delete=models.CASCADE, related_name="alerts")
    alert_code = models.CharField(max_length=50, unique=True)
    status = models.CharField(max_length=20, choices=ALERT_STATUS, default="NEW")
    notification_sent = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.alert_code
