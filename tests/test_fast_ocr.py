import unittest
from unittest.mock import Mock

from PIL import Image

from src.scripts.modular_pipeline.ocr.fast import FastBottleOCR, combine_position_fields
from src.scripts.modular_pipeline.pipeline_config import CAMERA_INSPECTION_ORDER


class FastOCRTests(unittest.TestCase):
    def setUp(self):
        self.images = {c: Image.new("RGB", (32, 30)) for c in CAMERA_INSPECTION_ORDER}
        self.models = Mock()
        self.reader = FastBottleOCR(self.models)

    def stage(self, fields, batches):
        self.models.detect.return_value = {
            c: [dict(field=f, box=[8, 8, 22, 20], field_confidence=.8) for f in camera_fields]
            for c, camera_fields in zip(CAMERA_INSPECTION_ORDER, fields, strict=True)
        }
        self.models.recognize.side_effect = batches

    def test_consensus_uses_distinct_cameras_and_keeps_frame_provenance(self):
        self.stage([["tare_kg", "approval_until_date"], ["tare_kg"], ["tare_kg"]], [
            [("10,7kg", .7), ("2034", .9), ("10.7", .7), ("12.4", .97)],
        ])
        boxes = {c: dict(frame=45, track_id=i, box=[10, 30, 50, 70])
                 for i, c in enumerate(self.images)}
        views, fields = self.reader.read_bottle(self.images, boxes)
        self.assertEqual(fields["tare_kg"]["value"], 10.7)
        self.assertEqual(fields["tare_kg"]["best"]["frame"], 45)
        self.assertEqual(fields["approval_until_date"]["value"], "2034")
        self.assertEqual(views["front"]["image_size"], [32, 30])
        self.models.recognize.assert_called_once()

    def test_retry_only_missing_field_and_require_marking_for_alternative_punctuation(self):
        self.stage([["tare_kg", "approval_until_date"], [], []], [
            [("107", .99), ("2034", .99)], [("10:7", .99)], [("TARE10:7", .91), ("", 0.)],
        ])
        views, fields = self.reader.read_bottle(self.images)
        self.assertEqual(fields["tare_kg"]["value"], 10.7)
        self.assertEqual(fields["tare_kg"]["best"]["method"], "tilt-34")
        self.assertEqual(fields["approval_until_date"]["value"], "2034")
        self.assertEqual([len(c.args[0]) for c in self.models.recognize.call_args_list], [2, 1, 2])
        self.assertEqual(len(views["front"]["candidates"]), 2)

    def test_one_weak_year_is_withheld_and_conflicting_tares_are_ambiguous(self):
        self.stage([["tare_kg", "approval_until_date"], ["tare_kg"], []], [
            [("10.7", .9), ("2027", .8), ("12.5", .9)],
            [("", 0.), ("", 0.)],
            [("", 0.)] * 4,
        ])
        _, fields = self.reader.read_bottle(self.images)
        self.assertEqual(fields["approval_until_date"]["status"], "low_confidence")
        self.assertEqual(fields["tare_kg"]["status"], "ambiguous")
        self.assertIsNone(fields["tare_kg"]["value"])
        self.assertEqual(self.models.recognize.call_count, 3)

    def test_reject_out_of_range_net_and_multiple_values_and_never_invent_a_decimal(self):
        self.stage([["tare_kg", "approval_until_date"] for _ in self.images], [
            [("NET12.5KG", .99), ("2041", .99), ("10.5/12.5", .99), ("UN2036", .99),
             ("107", .99), ("1999", .99)],
            [("", 0.)] * 6,
            [("", 0.)] * 6,
        ])
        _, fields = self.reader.read_bottle(self.images)
        self.assertEqual([f["status"] for f in fields.values()], ["missing", "missing"])

    def test_net_suffix_and_invalid_calendar_dates_do_not_authorize_filling(self):
        self.stage([["tare_kg", "approval_until_date"], ["approval_until_date"], []], [
            [("13.4 KG NETTO", .97), ("2033-02-29", .99), ("03/04/2025", .95)],
            [("", 0.)] * 3,
            [("", 0.)] * 2,
        ])
        _, fields = self.reader.read_bottle(self.images)
        self.assertTrue(all(f["value"] is None for f in fields.values()))

        self.stage([["tare_kg", "approval_until_date"], [], []], [
            [("TARRA 10.7 KG NETTO 13 KG", .95), ("12/2040", .95)]
        ])
        _, fields = self.reader.read_bottle(self.images)
        self.assertEqual(fields["tare_kg"]["value"], 10.7)
        self.assertEqual(fields["approval_until_date"]["value"], "2040")

    def test_missing_field_boxes_skip_recognition_and_partial_passages_are_rejected(self):
        self.stage([[], [], []], [])
        _, fields = self.reader.read_bottle(self.images)
        self.assertTrue(all(f["value"] is None for f in fields.values()))
        self.models.recognize.assert_not_called()
        with self.assertRaisesRegex(ValueError, "one bottle"):
            self.reader.read_bottle({"front": self.images["front"]})

    def test_transforms_of_one_frame_count_once_and_equal_conflicts_are_withheld(self):
        def read(value, frame):
            observations = [dict(camera="front", frame=frame, method=method)
                            for method in ("raw", "contrast")]
            return {"tare_kg": dict(status="accepted", value=value,
                                    alternatives=[dict(value=value, observations=observations)]),
                    "approval_until_date": dict(status="missing", value=None)}

        early, late = read(10.7, 10), read(10.7, 30)
        middle = read(16.7, 20)
        conflict = combine_position_fields({"middle": middle, "early": early})
        self.assertEqual(conflict["tare_kg"]["status"], "ambiguous")
        confirmed = combine_position_fields({"middle": middle, "early": early, "late": late})
        self.assertEqual(confirmed["tare_kg"]["value"], 10.7)
        self.assertEqual(confirmed["tare_kg"]["alternatives"][0]["exposures"], 2)
