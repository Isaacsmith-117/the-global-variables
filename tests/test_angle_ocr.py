import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pandas as pd

from src.scripts.modular_pipeline.ocr.angles import _confirm, read_angles


def reading(camera, frame, value, *, fresh=True):
    return dict(field="tare_kg", camera=camera, frame=frame, value=value,
                ocr_confidence=.96, field_confidence=.8, labeled=True,
                source="extra_angle" if fresh else "field_region")


class AngleOCRTests(unittest.TestCase):
    def test_requires_fresh_independent_support_and_rejects_competing_values(self):
        old = reading("front", 3, 10.91, fresh=False)
        new = reading("left", 9, 10.94)
        self.assertIsNone(_confirm("tare_kg", [new] * 4))
        self.assertIsNone(_confirm("tare_kg", [old, reading("left", 9, 10.94, fresh=False)]))
        self.assertEqual(_confirm("tare_kg", [old, new]), 10.91)
        conflict = [reading("front", 14, 11.0), reading("left", 10, 11.0)]
        self.assertIsNone(_confirm("tare_kg", [old, new, *conflict]))

    def test_retries_only_distinct_eligible_frames_before_camera_deadline(self):
        width, height = 1000, 100
        capture = Mock()
        capture.get.side_effect = {cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height}.__getitem__
        capture.read.return_value = True, np.zeros((height, width, 3), np.uint8)
        centers = [(2, 170), (5, 250), (5, 250), (9, 355), (13, 425),
                   (16, 575), (19, 645), (20, 750), (60, 830)]
        group = pd.DataFrame([(f, 4, x - 40, 0, x + 40, 80) for f, x in centers],
                             columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
        camera = "back_left"
        prior = {"middle": {camera: {"frame": 8}}, "late": {camera: {"frame": 13}}}
        passage = SimpleNamespace(crossings=[(0, 4, 8)], groups=[group], captures=[capture],
                                  offsets=[3], start=0, end=50, fps=4)
        models = Mock()
        models.detect.return_value = {camera: [dict(field="tare_kg", field_confidence=.8, box=[0, 0, 60, 30])]}
        models.recognize.side_effect = lambda images: [("10.9", .96)] * len(images)
        values, last = read_angles(models, ["tare_kg"], [reading("front", 5, 10.9, fresh=False)],
                                   prior, passage, 12)
        # Native frames 16 and 19 align to 13 and 16. Frame 20 exceeds the four-frame allowance.
        self.assertEqual([call.args[1] for call in capture.set.call_args_list], [16, 19])
        self.assertEqual(last, 16)
        self.assertEqual(values, {"tare_kg": 10.9})
