import unittest
from unittest.mock import Mock

from src.scripts.modular_pipeline.selective_ocr import SelectiveBottleOCR


class SelectiveOCRTests(unittest.TestCase):
    def setUp(self):
        self.primary = Mock()
        self.wide = Mock()
        self.angles = Mock()
        self.passage = Mock(offsets=(0, -2, -4))
        self.passage.at.return_value = ({}, {})
        self.reader = SelectiveBottleOCR(self.primary, self.wide, self.angles)
        self.boxes = {"back_left": {"frame": 10}, "back_right": {"frame": 8}, "front": {"frame": 6}}

    def test_selects_retry_per_field_and_records_last_used_frame(self):
        fields = {name: {"status": "missing", "value": None}
                  for name in ("tare_kg", "approval_until_date")}
        readings = [dict(field="tare_kg", value=15.4, ocr_confidence=.70, field_confidence=.03)]
        self.primary.read_fields.return_value = ({"ocr_fields": fields}, readings)
        self.wide.read.return_value = {"approval_until_date": 2031}
        self.angles.return_value = {"tare_kg": 15.4}, 15

        result = self.reader.read_passage({}, self.boxes, self.passage)
        self.assertEqual(self.wide.read.call_args.args[2], {"approval_until_date"})
        self.assertEqual(self.angles.call_args.args[1], {"tare_kg"})
        self.assertEqual(self.angles.call_args.args[-1], 10)
        self.assertEqual(result["ocr_last_frame"], 15)
        self.assertEqual(result["ocr_fallback"], {"tare_kg": "angle", "approval_until_date": "broad"})
        self.assertEqual([fields[f]["value"] for f in fields], [15.4, 2031])

    def test_veto_and_existing_year_survive_without_running_either_retry(self):
        fields = {"tare_kg": {"status": "conflict", "value": None},
                  "approval_until_date": {"status": "accepted", "value": 2031}}
        self.primary.read_fields.return_value = ({"ocr_fields": fields}, [])
        result = self.reader.read_passage({}, self.boxes, self.passage)
        self.assertEqual(result["ocr_fields"], fields)
        self.assertEqual(result["ocr_fallback"], {})
        self.assertEqual(result["ocr_last_frame"], 10)
        self.wide.read.assert_not_called()
        self.angles.assert_not_called()
