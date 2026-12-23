from django.db import models


class Camera(models.Model):

    CAMERA_TYPES = [
        ('WEBCAM', 'Webcam'),
        ('IP_CAMERA', 'IP Camera'),
        ('VIDEO_FILE', 'Video File'),
    ]

    name = models.CharField(max_length=100)

    camera_type = models.CharField(
        max_length=20,
        choices=CAMERA_TYPES,
        default='IP_CAMERA'
    )

    stream_url = models.CharField(
        max_length=500,
        blank=True,
        null=True
    )

    location = models.CharField(
        max_length=200,
        blank=True
    )

    is_active = models.BooleanField(default=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


class Incident(models.Model):

    INCIDENT_TYPES = [
        ('RESTRICTED_AREA_ENTRY', 'Restricted Area Entry'),
        ('FALL_DETECTION', 'Fall Detection'),
        ('VIOLENCE', 'Violence'),
        ('MULTIPLE_SIGNALS', 'Multiple Signals'),
    ]

    SEVERITY_LEVELS = [
        ('LOW', 'Low'),
        ('MEDIUM', 'Medium'),
        ('HIGH', 'High'),
        ('CRITICAL', 'Critical'),
    ]

    camera = models.ForeignKey(
        Camera,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='incidents'
    )

    person_track_id = models.IntegerField(
        null=True,
        blank=True
    )

    incident_type = models.CharField(
        max_length=50,
        choices=INCIDENT_TYPES
    )

    severity = models.CharField(
        max_length=20,
        choices=SEVERITY_LEVELS,
        default='MEDIUM'
    )

    description = models.TextField(blank=True)

    occurred_at = models.DateTimeField()

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.incident_type} - {self.severity}"


class Alert(models.Model):

    ALERT_STATUS = [
        ('NEW', 'New'),
        ('ACKNOWLEDGED', 'Acknowledged'),
        ('RESOLVED', 'Resolved'),
    ]

    incident = models.ForeignKey(
        Incident,
        on_delete=models.CASCADE,
        related_name='alerts'
    )

    alert_code = models.CharField(
        max_length=50,
        unique=True
    )

    status = models.CharField(
        max_length=20,
        choices=ALERT_STATUS,
        default='NEW'
    )

    notification_sent = models.BooleanField(default=False)

    created_at = models.DateTimeField(auto_now_add=True)

    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.alert_code