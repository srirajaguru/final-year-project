import csv
import tempfile
import unittest
from pathlib import Path

from tools.build_ucf_crime_manifest import build_manifest, classify_video


class UCFCrimeManifestTests(unittest.TestCase):
    def test_classifies_anomaly_and_normal_video_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            abuse = root / "Videos" / "Abuse" / "Abuse001_x264.mp4"
            normal = root / "Videos" / "Training_Normal_Videos_Anomaly" / "Normal_Videos001_x264.mp4"
            abuse.parent.mkdir(parents=True)
            normal.parent.mkdir(parents=True)
            abuse.write_bytes(b"video")
            normal.write_bytes(b"video")

            self.assertEqual(classify_video(abuse, root), ("Abuse", 1))
            self.assertEqual(classify_video(normal, root), ("Normal", 0))

    def test_manifest_uses_official_split_and_temporal_annotations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "UCF_Crime"
            abuse = root / "Videos" / "Abuse" / "Abuse028_x264.mp4"
            normal = root / "Videos" / "Testing_Normal_Videos_Anomaly" / "Normal_Videos001_x264.mp4"
            abuse.parent.mkdir(parents=True)
            normal.parent.mkdir(parents=True)
            abuse.write_bytes(b"abnormal")
            normal.write_bytes(b"normal")

            split_dir = root / "UCF_Crimes-Train-Test-Split" / "Anomaly_Detection_splits"
            split_dir.mkdir(parents=True)
            (split_dir / "Anomaly_Train.txt").write_text(
                "Abuse/Abuse028_x264.mp4\n", encoding="utf-8"
            )
            (split_dir / "Anomaly_Test.txt").write_text(
                "Abuse/Abuse029_x264.mp4\n", encoding="utf-8"
            )
            (root / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt").write_text(
                "Abuse028_x264.mp4 Abuse 165 240 -1 -1\n", encoding="utf-8"
            )

            output = root.parent / "manifests" / "ucf.csv"
            summary = build_manifest(root, output)

            with output.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            by_name = {row["video_name"]: row for row in rows}

            self.assertEqual(summary["videos_indexed"], 2)
            self.assertEqual(by_name["Abuse028_x264.mp4"]["event_class"], "Abuse")
            self.assertEqual(by_name["Abuse028_x264.mp4"]["official_split"], "train")
            self.assertEqual(by_name["Abuse028_x264.mp4"]["temporal_start_frame_1"], "165")
            self.assertEqual(by_name["Normal_Videos001_x264.mp4"]["anomaly_label"], "0")
            self.assertTrue(output.with_suffix(".summary.json").exists())


if __name__ == "__main__":
    unittest.main()
