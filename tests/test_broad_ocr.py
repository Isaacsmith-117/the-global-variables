import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.scripts.modular_pipeline.broad_ocr import BroadOCR, TARE, YEAR, _Line


class BroadOCRTests(unittest.TestCase):
    def setUp(self):
        self.reader = BroadOCR(Mock(), Mock())
        self.result = {"ocr_fields": {TARE: {"value": None}, YEAR: {"value": None}},
                       "ocr": {}, "ocr_samples": {}}

    def read(self, *samples, fields=(TARE, YEAR), readings=()):
        images = {"middle": {}}
        with patch.object(self.reader, "_lines", return_value=samples):
            return self.reader.read(images, images, fields, self.result, readings)

    @staticmethod
    def line(text, *, camera="front", frame=50):
        return _Line("middle", camera, frame, 100, 80, 8, text, .95)

    def test_multiple_crops_of_one_image_cannot_confirm_a_weight(self):
        tare = self.line("TARRA 10,75 KG")
        self.assertIsNone(self.read(tare, tare)[TARE])
        other_angle = self.line("TARRA 10,75 KG", frame=65)
        self.assertEqual(self.read(tare, other_angle)[TARE], 10.75)

    def test_an_independent_detector_read_can_confirm_the_year(self):
        year = self.line("2034")
        field_read = dict(field=YEAR, camera="front", frame=50, value=2034,
                          ocr_confidence=.70, field_confidence=.03)
        self.assertIsNone(self.read(year, fields=[YEAR], readings=[field_read])[YEAR])
        field_read["camera"] = "back_left"
        self.assertEqual(self.read(year, fields=[YEAR], readings=[field_read]), {YEAR: 2034})

    def test_weight_and_manufacture_labels_exclude_unrelated_numbers(self):
        lines = [self.line(text, camera=cam) for text in ("MFG 2019", "NET 15.20 KG")
                 for cam in ("back_right", "front")]
        self.assertEqual(self.read(*lines), {TARE: None, YEAR: None})

    def test_equally_supported_years_remain_blank(self):
        lines = [self.line("VALID " + year, camera=cam) for year in ("2030", "2039")
                 for cam in ("front", "back_left")]
        self.assertIsNone(self.read(*lines)[YEAR])

    def test_no_requested_fields_skip_inference(self):
        self.assertEqual(self.reader.read({}, {}, [], self.result, []), {})
        self.reader.detector.run.assert_not_called()

    def test_small_crop_with_no_text(self):
        maps = np.zeros((1, 1, 480, 640), np.float32)
        self.reader.detector.run.return_value = [maps]
        image = np.zeros((1, 1, 3), np.uint8)
        self.assertEqual(self.reader._lines({"front": image}, {"front": {"frame": 1}}, "early"), [])
        self.reader.recognize.assert_not_called()
