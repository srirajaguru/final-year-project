import tempfile
import unittest
from pathlib import Path

from ai_engine.api.artifacts import resolve_analysis_artifact


class AnalysisArtifactPathTests(unittest.TestCase):
    def test_resolves_video_under_analysis_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = resolve_analysis_artifact(
                "a" * 32, "annotated_video.mp4", root=root
            )
            self.assertEqual(path, root.resolve() / ("a" * 32) / "annotated_video.mp4")

    def test_resolves_evidence_image_inside_evidence_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = resolve_analysis_artifact(
                "a" * 32, "event_059.jpg", root=root
            )
            self.assertEqual(
                path,
                root.resolve() / ("a" * 32) / "evidence" / "event_059.jpg",
            )

    def test_rejects_invalid_analysis_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                resolve_analysis_artifact("../outside", "report.json", root=Path(temporary))

    def test_rejects_unapproved_artifact_filename(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                resolve_analysis_artifact("a" * 32, "../../secrets.txt", root=Path(temporary))


if __name__ == "__main__":
    unittest.main()
