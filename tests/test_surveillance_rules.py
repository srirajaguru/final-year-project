import unittest

from ai_engine.analysis.surveillance_rules import (
    CrowdDensityDetector,
    LoiteringDetector,
    validate_zone_coordinates,
)


class SurveillanceRuleTests(unittest.TestCase):
    def test_zone_polygon_is_validated_and_normalized(self):
        zone = validate_zone_coordinates([[0, 0], [1, 0], [1, 1], [0, 1]])
        self.assertEqual(zone[0], [0.0, 0.0])
        with self.assertRaises(ValueError):
            validate_zone_coordinates([[0.2, 0.2], [1.2, 0.2], [0.8, 1]])

    def test_loitering_requires_continuous_stationary_dwell_and_emits_once(self):
        detector = LoiteringDetector(dwell_seconds=10, stationary_speed_threshold=0.015)
        self.assertIsNone(detector.update(4, 0.0, 0.0))
        self.assertIsNone(detector.update(4, 5.0, 0.01))
        event = detector.update(4, 10.0, 0.0)
        self.assertEqual(event["event"], "LOITERING")
        self.assertEqual(event["track_id"], 4)
        self.assertIsNone(detector.update(4, 15.0, 0.0))
        detector.update(4, 16.0, 0.08)
        self.assertIsNone(detector.update(4, 17.0, 0.0))
        self.assertEqual(len(detector.events), 1)

    def test_crowd_requires_sustained_threshold_and_resets_when_count_drops(self):
        detector = CrowdDensityDetector(min_people=3, confirmation_seconds=5)
        self.assertIsNone(detector.update([1, 2, 3], 0.0))
        self.assertIsNone(detector.update([1, 2, 3, 4], 4.0))
        event = detector.update([1, 2, 3], 5.0, frame_number=150)
        self.assertEqual(event["people_count"], 3)
        self.assertEqual(event["event"], "CROWD_ANOMALY")
        self.assertIsNone(detector.update([1, 2, 3], 6.0))
        detector.update([1], 7.0)
        self.assertIsNone(detector.update([1, 2, 3], 8.0))
        self.assertEqual(len(detector.events), 1)


if __name__ == "__main__":
    unittest.main()
