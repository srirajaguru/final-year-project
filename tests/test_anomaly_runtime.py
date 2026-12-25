import tempfile
import unittest
from pathlib import Path

from ai_engine.classification.anomaly_runtime import VideoAnomalyRuntime


class VideoAnomalyRuntimeTests(unittest.TestCase):
    def test_missing_checkpoint_is_reported_as_inactive_without_loading_torch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "not-trained.pt"
            runtime = VideoAnomalyRuntime(checkpoint)
            status = runtime.get_status()

        self.assertFalse(status["available"])
        self.assertFalse(status["loaded"])
        self.assertEqual(status["status"], "checkpoint_missing")
        self.assertIn("not-trained.pt", status["checkpoint_path"])


if __name__ == "__main__":
    unittest.main()
