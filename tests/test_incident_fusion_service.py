import unittest

from ai_engine.analysis.incident_fusion_service import IncidentFusionService


class IncidentFusionServiceTests(unittest.TestCase):
    def test_spatial_and_sudden_movement_fuse(self):
        service = IncidentFusionService(time_window=5)
        result = service.fuse_events(
            spatial_events=[{"track_id": 7, "timestamp": 12.0}],
            sudden_movement_events=[{"track_id": 7, "timestamp": 13.0}],
        )
        self.assertEqual(result["total_alerts"], 1)
        alert = result["alerts"][0]
        self.assertEqual(alert["incident_type"], "MULTIPLE_SIGNALS")
        self.assertEqual(alert["evidence"], ["RESTRICTED_AREA_ENTRY", "SUDDEN_MOVEMENT"])
        self.assertFalse(alert["vit_features_available"])

    def test_unmatched_sudden_movement_is_a_general_anomaly_candidate(self):
        service = IncidentFusionService()
        result = service.fuse_events(
            spatial_events=[],
            sudden_movement_events=[{"track_id": 4, "timestamp": 3.5}],
        )
        alert = result["alerts"][0]
        self.assertEqual(alert["incident_type"], "SUDDEN_MOVEMENT_ANOMALY")
        self.assertEqual(alert["evidence"], ["SUDDEN_MOVEMENT"])
        self.assertTrue(alert["requires_human_review"])

    def test_loitering_and_crowd_events_create_reviewable_candidates(self):
        service = IncidentFusionService()
        result = service.fuse_events(
            spatial_events=[],
            sudden_movement_events=[],
            loitering_events=[{
                "track_id": 12, "timestamp": 18.0, "dwell_seconds": 20.0,
            }],
            crowd_events=[{
                "track_id": None, "timestamp": 24.0,
                "people_count": 7, "duration_seconds": 5.0,
            }],
        )
        self.assertEqual(result["total_alerts"], 2)
        self.assertEqual(result["alerts"][0]["incident_type"], "LOITERING")
        self.assertEqual(result["alerts"][0]["track_id"], 12)
        self.assertEqual(result["alerts"][1]["incident_type"], "CROWD_ANOMALY")
        self.assertIsNone(result["alerts"][1]["track_id"])
        self.assertTrue(all(alert["requires_human_review"] for alert in result["alerts"]))


    def test_temporal_spatial_and_loitering_signals_merge_for_same_object(self):
        service = IncidentFusionService(time_window=5)
        result = service.fuse_events(
            spatial_events=[{
                "track_id": 8, "object_class": "person", "timestamp": 10.0,
            }],
            sudden_movement_events=[{
                "track_id": 8, "object_class": "person", "timestamp": 12.0,
            }],
            loitering_events=[{
                "track_id": 8, "object_class": "person",
                "timestamp": 14.0, "dwell_seconds": 20.0,
            }],
        )
        self.assertEqual(result["total_alerts"], 1)
        alert = result["alerts"][0]
        self.assertEqual(alert["incident_type"], "MULTIPLE_SIGNALS")
        self.assertEqual(alert["object_class"], "person")
        self.assertEqual(alert["track_id"], 8)
        self.assertEqual(alert["signal_count"], 3)
        self.assertIn("RESTRICTED_AREA_ENTRY", alert["evidence"])
        self.assertIn("SUDDEN_MOVEMENT", alert["evidence"])
        self.assertTrue(alert["requires_human_review"])

    def test_signals_from_different_objects_are_not_merged(self):
        service = IncidentFusionService(time_window=5)
        result = service.fuse_events(
            spatial_events=[{
                "track_id": 8, "object_class": "person", "timestamp": 10.0,
            }],
            sudden_movement_events=[{
                "track_id": 21, "object_class": "car", "timestamp": 11.0,
            }],
        )
        self.assertEqual(result["total_alerts"], 2)
        self.assertEqual(
            {alert["incident_type"] for alert in result["alerts"]},
            {"RESTRICTED_AREA_ENTRY", "VEHICLE_ANOMALY"},
        )

    def test_vehicle_zone_entry_is_distinct_from_person_intrusion(self):
        service = IncidentFusionService()
        result = service.fuse_events(
            spatial_events=[{
                "track_id": 5, "object_class": "car", "timestamp": 2.0,
            }],
            sudden_movement_events=[],
        )
        alert = result["alerts"][0]
        self.assertEqual(alert["incident_type"], "VEHICLE_ZONE_ENTRY")
        self.assertEqual(alert["object_class"], "car")

    def test_video_level_mil_candidate_is_general_and_requires_review(self):
        service = IncidentFusionService()
        result = {
            "video_score": 0.87,
            "threshold": 0.62,
            "model": "UCF-Crime ViT + MIL video anomaly scorer",
        }
        alert = service.add_video_anomaly_candidate(result, timestamp=12.5)
        self.assertEqual(alert["incident_type"], "GENERAL_ANOMALY")
        self.assertIsNone(alert["track_id"])
        self.assertEqual(alert["timestamp"], 12.5)
        self.assertEqual(alert["anomaly_score"], 0.87)
        self.assertTrue(alert["requires_human_review"])
        self.assertEqual(alert["severity"], "MEDIUM")

    def test_video_level_mil_candidate_is_not_created_below_threshold(self):
        service = IncidentFusionService()
        alert = service.add_video_anomaly_candidate({
            "video_score": 0.21,
            "threshold": 0.62,
        })
        self.assertIsNone(alert)
        self.assertEqual(service.alerts, [])

    def test_vit_enrichment_skips_video_level_alerts_without_track_ids(self):
        service = IncidentFusionService()
        alerts = [{
            "track_id": None,
            "timestamp": 2.0,
            "incident_type": "GENERAL_ANOMALY",
            "evidence": ["UCF_CRIME_MIL_VIDEO_ANOMALY"],
            "vit_features_available": True,
            "vit_feature_dimensions": 768,
        }]
        service.attach_vit_features(alerts, [], feature_dimensions=768)
        self.assertTrue(alerts[0]["vit_features_available"])
        self.assertEqual(alerts[0]["vit_feature_dimensions"], 768)

    def test_vit_enrichment_is_after_fusion_and_metadata_only(self):
        service = IncidentFusionService()
        result = service.fuse_events(
            spatial_events=[],
            sudden_movement_events=[{"track_id": 9, "timestamp": 1.0}],
        )
        service.attach_vit_features(result["alerts"], [9])
        alert = result["alerts"][0]
        self.assertTrue(alert["vit_features_available"])
        self.assertEqual(alert["vit_feature_dimensions"], 768)
        self.assertNotIn("FALL_DETECTED_BY_VIT", alert["evidence"])

    def test_fusion_window_is_measured_from_first_signal_not_chained(self):
        service = IncidentFusionService(time_window=5)
        result = service.fuse_events(
            spatial_events=[{"track_id": 3, "object_class": "person", "timestamp": 0.0}],
            sudden_movement_events=[{"track_id": 3, "object_class": "person", "timestamp": 4.0}],
            loitering_events=[{
                "track_id": 3, "object_class": "person",
                "timestamp": 8.0, "dwell_seconds": 20.0,
            }],
        )
        self.assertEqual(result["total_alerts"], 2)
        self.assertEqual(result["alerts"][0]["incident_type"], "MULTIPLE_SIGNALS")
        self.assertEqual(result["alerts"][0]["signal_count"], 2)
        self.assertEqual(result["alerts"][1]["incident_type"], "LOITERING")
        self.assertEqual(result["alerts"][1]["timestamp"], 8.0)

    def test_vit_feature_matching_uses_object_class_and_track_id(self):
        service = IncidentFusionService()
        alerts = [
            {"track_id": 4, "object_class": "person", "evidence": []},
            {"track_id": 4, "object_class": "car", "evidence": []},
        ]
        service.attach_vit_features(alerts, {("person", 4)})
        self.assertTrue(alerts[0]["vit_features_available"])
        self.assertFalse(alerts[1]["vit_features_available"])
        self.assertEqual(
            alerts[0]["visual_verification_status"],
            "FEATURES_EXTRACTED_HUMAN_REVIEW_REQUIRED",
        )
        self.assertEqual(
            alerts[1]["visual_verification_status"],
            "FEATURES_UNAVAILABLE_HUMAN_REVIEW_REQUIRED",
        )


if __name__ == "__main__":
    unittest.main()
