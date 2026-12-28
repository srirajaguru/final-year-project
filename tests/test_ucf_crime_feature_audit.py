import csv
import tempfile
import unittest
from pathlib import Path

from tools.audit_ucf_crime_features import audit_feature_manifest


class UCFCrimeFeatureAuditTests(unittest.TestCase):
    def _write_manifest(self, root, rows):
        manifest = root / "features.csv"
        fields = ["video_name", "video_path", "event_class", "anomaly_label", "official_split", "feature_path"]
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return manifest

    def test_balanced_feature_manifest_is_ready_for_pilot_training_and_test(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = []
            for split, label, name in [
                ("train", "0", "normal_train_1"),
                ("train", "0", "normal_train_2"),
                ("train", "1", "abuse_train_1"),
                ("train", "1", "abuse_train_2"),
                ("test", "0", "normal_test_1"),
                ("test", "1", "road_test_1"),
            ]:
                feature = root / f"{name}.npz"
                feature.write_bytes(b"cached-feature-placeholder")
                rows.append({
                    "video_name": name,
                    "event_class": "Normal" if label == "0" else ("Abuse" if "abuse" in name else "RoadAccidents"),
                    "anomaly_label": label,
                    "official_split": split,
                    "feature_path": str(feature),
                })

            summary = audit_feature_manifest(self._write_manifest(root, rows))

        self.assertTrue(summary["training_ready"])
        self.assertTrue(summary["official_test_evaluation_ready"])
        self.assertEqual(summary["counts"]["train"], {"normal": 2, "anomalous": 2})

    def test_missing_features_and_train_test_overlap_block_readiness(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = [
                {"video_name": "same_video", "event_class": "Abuse", "anomaly_label": "1",
                 "official_split": "train", "feature_path": str(root / "missing_train.npz")},
                {"video_name": "same_video", "event_class": "Abuse", "anomaly_label": "1",
                 "official_split": "test", "feature_path": str(root / "missing_test.npz")},
                {"video_name": "normal_train_1", "event_class": "Normal", "anomaly_label": "0",
                 "official_split": "train", "feature_path": str(root / "missing_normal_1.npz")},
                {"video_name": "normal_train_2", "event_class": "Normal", "anomaly_label": "0",
                 "official_split": "train", "feature_path": str(root / "missing_normal_2.npz")},
            ]
            summary = audit_feature_manifest(self._write_manifest(root, rows))

        self.assertFalse(summary["training_ready"])
        self.assertFalse(summary["official_test_evaluation_ready"])
        self.assertEqual(summary["train_test_video_overlap"], ["same_video"])
        self.assertGreater(len(summary["missing_feature_files"]["train"]), 0)

    def test_distinct_video_paths_with_same_basename_are_not_treated_as_leakage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = [
                {"video_name": "same.mp4", "video_path": "train/Abuse/same.mp4",
                 "event_class": "Abuse", "anomaly_label": "1", "official_split": "train",
                 "feature_path": str(root / "missing_train.npz")},
                {"video_name": "same.mp4", "video_path": "test/Abuse/same.mp4",
                 "event_class": "Abuse", "anomaly_label": "1", "official_split": "test",
                 "feature_path": str(root / "missing_test.npz")},
            ]
            summary = audit_feature_manifest(self._write_manifest(root, rows))

        self.assertEqual(summary["train_test_video_overlap"], [])


if __name__ == "__main__":
    unittest.main()
