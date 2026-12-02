import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import Mock

import cv2
import numpy as np
import pandas as pd

from src.scripts.modular_pipeline.m1_video_parser import match_crossings
from src.scripts.modular_pipeline.orchestrator import inspect_crossings, main
from src.scripts.modular_pipeline.selective_ocr import SelectiveBottleOCR
from src.scripts.modular_pipeline.passage_crops import position_crops


class Capture:
    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 100, cv2.CAP_PROP_FPS: 25}[prop]

    def set(self, prop, frame):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self.frame = frame
        return True

    def grab(self):
        self.frame += 1
        return True

    def read(self):
        result = np.full((20, 100, 3), self.frame, dtype=np.uint8)
        self.frame += 1
        return True, result


def track(track_id, positions):
    return pd.DataFrame([(frame, track_id, x-4, 2, x+4, 17) for frame, x in positions],
                        columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


class PassageCropTests(unittest.TestCase):
    def test_reverse_travel_uses_each_frames_box(self):
        group = track(7, [(1, 80), (2, 70), (3, 50), (4, 30)])
        args = [Capture()], [group], [(0, 7, 3)], [0], 0, 5
        for position, frame, x in (("early", 2, 70), ("middle", 3, 50), ("late", 4, 30)):
            crops, boxes = position_crops(position, *args)
            self.assertEqual(boxes["back_left"], dict(track_id=7, frame=frame, box=[x-4, 2, x+4, 17]))
            self.assertEqual(crops["back_left"].getpixel((0, 0)), (frame,) * 3)

    def test_ignores_duplicate_and_out_of_clip_frames_and_breaks_stopped_bottle_ties(self):
        group = track(5, [(5, 28), (6, 30), (6, 30), (7, 31), (8, 31), (9, 50), (11, 70)])
        args = [Capture()], [group], [(0, 5, 9)], [4], 2, 7
        _, boxes = position_crops("early", *args)
        self.assertEqual(boxes["back_left"]["frame"], 7)
        self.assertEqual(position_crops("late", *args), ({}, {}))

    def test_multiview_uses_only_matched_track_and_leaves_middle_available(self):
        tracks = [track(i, [(1, 30), (3, 50), (4, 70), (5, 74)]) for i in (10, 20, 30)]
        tracks[1] = track(20, [(2, 45), (3, 50), (4, 70)])  # no valid early exposure
        tracks[2] = tracks[2].iloc[:2]  # no valid late exposure
        unrelated = track(99, [(1, 30), (3, 50), (4, 70)])
        tracks = [pd.concat([g, unrelated], ignore_index=True) for g in tracks]
        events = [[(i, 3)] for i in (10, 20, 30)]
        classifier = Mock()
        classifier.predict.return_value = {"status": "OK"}
        field_reader = Mock()
        field_reader.read_fields.return_value = ({"ocr_fields": {}}, [])
        reader = SelectiveBottleOCR(field_reader, Mock(), Mock())
        predictions = inspect_crossings(classifier, [Capture() for _ in tracks], tracks, events,
                                        [0, 0, 0], 0, 6, passages=match_crossings(events, [0, 0, 0]),
                                        selective_ocr=reader)
        middle, boxes, samples = field_reader.read_fields.call_args.args
        self.assertIs(classifier.predict.call_args.args[0], middle)
        self.assertEqual({box["frame"] for box in boxes.values()}, {3})
        self.assertEqual(set(samples["early"][1]), {"front", "back_left"})
        self.assertEqual(set(samples["late"][1]), {"back_left", "back_right"})
        self.assertEqual({box["track_id"] for _, positions in samples.values()
                          for box in positions.values()} - {10, 20, 30}, set())
        self.assertEqual(samples["late"][1]["back_left"]["frame"], 4)
        self.assertEqual((predictions[1]["ready_frame"], predictions[1]["ocr_last_frame"]), (3, 5))

    def test_chooses_sharp_upper_bottle_and_records_frame_horizon(self):
        class TexturedCapture(Capture):
            def read(self):
                frame = self.frame
                ok, image = super().read()
                if frame == 5:
                    image[:10, ::2] = 255
                if frame == 7:
                    image[15:, ::2] = 255  # sharp lower edge, below the markings
                return ok, image

        group = track(4, [(1, 25), (3, 50), (5, 66), (6, 70), (7, 74)])
        candidates = {}
        _, boxes = position_crops("late", [TexturedCapture()], [group], [(0, 4, 3)], [0], 0, 8,
                                  candidate_frames=candidates)
        self.assertEqual(candidates["back_left"], [6, 5, 7])
        self.assertEqual(boxes["back_left"]["frame"], 5)

    def test_reader_modes_are_mutually_exclusive(self):
        error = StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            main(["--fast-ocr", ".", "--selective-ocr", "."])
        self.assertIn("not allowed with argument", error.getvalue())
