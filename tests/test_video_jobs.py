import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_engine.api import jobs


class VideoJobStoreTests(unittest.TestCase):
    def test_job_status_is_persisted_and_updated(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(jobs, "JOB_ROOT", Path(temporary)):
                job_id = "a" * 32
                created = jobs.create_job(job_id, "sample.mp4")
                self.assertEqual(created["status"], "queued")
                self.assertEqual(created["progress"], 0)

                jobs.update_job(
                    job_id,
                    status="processing",
                    stage="detection_tracking",
                    progress=35,
                    frames_processed=100,
                    total_frames=300,
                )
                stored = jobs.get_job(job_id)

                self.assertEqual(stored["status"], "processing")
                self.assertEqual(stored["progress"], 35)
                self.assertEqual(stored["frames_processed"], 100)
                self.assertEqual(stored["total_frames"], 300)

    def test_job_persists_camera_zone_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(jobs, "JOB_ROOT", Path(temporary)):
                zone = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
                jobs.create_job(
                    "c" * 32, "camera.mp4", camera_id=7, zone_coordinates=zone
                )
                stored = jobs.get_job("c" * 32)
                self.assertEqual(stored["camera_id"], 7)
                self.assertEqual(stored["zone_coordinates"], zone)

    def test_job_ids_are_validated(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(jobs, "JOB_ROOT", Path(temporary)):
                self.assertIsNone(jobs.get_job("../outside"))
                with self.assertRaises(ValueError):
                    jobs.create_job("../outside", "sample.mp4")

    def test_restart_recovery_marks_queued_jobs_failed(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(jobs, "JOB_ROOT", Path(temporary)):
                jobs.create_job("b" * 32, "sample.mp4")
                self.assertEqual(jobs.recover_incomplete_jobs(), 1)
                recovered = jobs.get_job("b" * 32)
                self.assertEqual(recovered["status"], "failed")
                self.assertEqual(recovered["stage"], "interrupted")


if __name__ == "__main__":
    unittest.main()
