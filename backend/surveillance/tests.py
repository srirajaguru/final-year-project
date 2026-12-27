from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import RequestFactory, SimpleTestCase, override_settings
from rest_framework.test import APIRequestFactory, force_authenticate

from .views import (
    _signed_artifact_url,
    _valid_artifact_token,
    process_video_proxy,
)


@override_settings(
    SECRET_KEY="test-secret-key",
    AI_ENGINE_BASE_URL="http://127.0.0.1:8001",
    AI_ENGINE_REQUEST_TIMEOUT_SECONDS=45,
    ROOT_URLCONF="config.urls",
)
class AIEngineProxyTests(SimpleTestCase):
    def setUp(self):
        self.factory = APIRequestFactory()
        self.user = SimpleNamespace(is_authenticated=True)

    @patch("surveillance.views.requests.post")
    def test_authenticated_video_upload_is_forwarded_to_fastapi_and_urls_are_rewritten(self, post):
        analysis_id = "a" * 32
        payload = {
            "status": "success",
            "artifacts": {
                "analysis_id": analysis_id,
                "annotated_video_url": f"/analysis-jobs/{analysis_id}/video",
                "report_url": f"/analysis-jobs/{analysis_id}/report",
                "evidence_images": [{
                    "alert_id": "AI-test-1",
                    "url": f"/analysis-jobs/{analysis_id}/evidence/event_001.jpg",
                }],
            },
            "results": {
                "incident_fusion": {
                    "alerts": [{
                        "alert_id": "AI-test-1",
                        "evidence_image_url": f"/analysis-jobs/{analysis_id}/evidence/event_001.jpg",
                    }]
                }
            },
        }
        upstream = Mock()
        upstream.ok = True
        upstream.status_code = 200
        upstream.json.return_value = payload
        post.return_value = upstream

        upload = SimpleUploadedFile(
            "sample.mp4", b"small test video", content_type="video/mp4"
        )
        request = self.factory.post(
            "/api/ai/process-video/",
            {"file": upload},
            format="multipart",
        )
        force_authenticate(request, user=self.user)

        response = process_video_proxy(request)

        self.assertEqual(response.status_code, 200)
        post.assert_called_once()
        self.assertTrue(
            post.call_args.args[0].startswith("http://127.0.0.1:8001/")
        )
        self.assertEqual(post.call_args.kwargs["timeout"], (10, 45))
        video_url = response.data["artifacts"]["annotated_video_url"]
        self.assertTrue(video_url.startswith("/api/ai/analysis-jobs/"))
        self.assertIn("/video/?token=", video_url)
        evidence_url = response.data["artifacts"]["evidence_images"][0]["url"]
        self.assertIn("/evidence/event_001.jpg/?token=", evidence_url)
        alert_evidence_url = response.data["results"]["incident_fusion"]["alerts"][0]["evidence_image_url"]
        self.assertEqual(alert_evidence_url, evidence_url)

    def test_video_upload_requires_file(self):
        request = self.factory.post("/api/ai/process-video/", {}, format="multipart")
        force_authenticate(request, user=self.user)
        response = process_video_proxy(request)
        self.assertEqual(response.status_code, 400)

    def test_signed_artifact_link_is_valid_for_its_resource(self):
        analysis_id = "b" * 32
        url = _signed_artifact_url(analysis_id, "video")
        token = parse_qs(urlsplit(url).query)["token"][0]
        request = RequestFactory().get("/artifact/", {"token": token})

        self.assertTrue(_valid_artifact_token(request, analysis_id, "video"))
        self.assertFalse(_valid_artifact_token(request, analysis_id, "report"))


if __name__ == "__main__":
    import unittest
    unittest.main()
