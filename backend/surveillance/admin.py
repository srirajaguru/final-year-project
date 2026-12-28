from django.contrib import admin
from .models import Camera, Incident, Alert


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'name',
        'camera_type',
        'location',
        'is_active',
        'created_at'
    )

    list_filter = ('camera_type', 'is_active')
    search_fields = ('name', 'location')


@admin.register(Incident)
class IncidentAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'camera',
        'person_track_id',
        'object_track_id',
        'object_class',
        'incident_type',
        'severity',
        'occurred_at'
    )

    list_filter = ('incident_type', 'severity')
    search_fields = ('description', 'object_class')


@admin.register(Alert)
class AlertAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'alert_code',
        'incident',
        'status',
        'notification_sent',
        'created_at'
    )

    list_filter = ('status', 'notification_sent')
    search_fields = ('alert_code',)