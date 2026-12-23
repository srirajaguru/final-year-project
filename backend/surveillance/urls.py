from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import ingest_ai_alert

from .views import (
    health_check,
    CameraViewSet,
    IncidentViewSet,
    AlertViewSet
)

router = DefaultRouter()

router.register('cameras', CameraViewSet)
router.register('incidents', IncidentViewSet)
router.register('alerts', AlertViewSet)

urlpatterns = [
    path('health/', health_check, name='health-check'),
    path('', include(router.urls)),
    path('ai/ingest/', ingest_ai_alert, name='ai-alert-ingest'),
]
