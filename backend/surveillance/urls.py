from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import (
    health_check,
    ingest_ai_alert,
    process_video_proxy,
    proxy_video_job,
    proxy_analysis_video,
    proxy_analysis_report,
    proxy_analysis_evidence,
    CameraViewSet,
    IncidentViewSet,
    AlertViewSet,
)

router = DefaultRouter()
router.register("cameras", CameraViewSet)
router.register("incidents", IncidentViewSet)
router.register("alerts", AlertViewSet)

urlpatterns = [
    path("health/", health_check, name="health-check"),
    path("", include(router.urls)),
    path("ai/ingest/", ingest_ai_alert, name="ai-alert-ingest"),
    path("ai/process-video/", process_video_proxy, name="ai-video-process"),
    path("ai/jobs/<str:job_id>/", proxy_video_job, name="ai-video-job-status"),
    path(
        "ai/analysis-jobs/<str:analysis_id>/video/",
        proxy_analysis_video,
        name="ai-analysis-video",
    ),
    path(
        "ai/analysis-jobs/<str:analysis_id>/report/",
        proxy_analysis_report,
        name="ai-analysis-report",
    ),
    path(
        "ai/analysis-jobs/<str:analysis_id>/evidence/<str:filename>/",
        proxy_analysis_evidence,
        name="ai-analysis-evidence",
    ),
]
