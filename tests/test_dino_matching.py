import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.scripts.modular_pipeline.video_parser.video_parser import VIDEO_CAMERAS, match_crossings
from src.scripts.modular_pipeline.orchestrator import inspect_crossings


class CalibratedMatchingTests(unittest.TestCase):
    def test_dino_finalizer_and_timer_for_complete_and_incomplete(self):
        events = [[(10, 24)], [(20, 22)], [(30, 20), (40, 200)]]
        offsets = [0, -2, -4]
        passages = match_crossings(events, offsets)
        tracks = [pd.DataFrame([(frame, tid, 1, 1, 5, 5) for tid, frame in cam],
                               columns=["frame", "track_id", "x1", "y1", "x2", "y2"]) for cam in events]
        caps = [Mock() for _ in events]
        for cap in caps:
            cap.set.return_value = True
            cap.read.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))
        model = Mock()
        model.predict.return_value = {"status": "OK"}
        finalize = Mock(side_effect=lambda p: {"action": "REVIEW" if p['status'] == "INCOMPLETE" else "FILL"})

        def run(full):
            return inspect_crossings(model, caps, tracks, events, offsets, 0, 50, passages=passages,
                                     include_outside=full, finalize=finalize)

        full = run(True)
        self.assertEqual(list(full), [1, 2])
        self.assertEqual(full[2]["matching_status"], "missing_camera")
        self.assertEqual(full[2]["crossings"], {"front": {"track_id": 40, "frame": 200}})
        self.assertEqual((full[2]["status"], full[2]["action"], full[2]["ready_frame"]), ("INCOMPLETE", "REVIEW", 204))
        self.assertFalse(full[2]["crossing_in_clip"])
        self.assertEqual(set(full[1]["crops"]), set(VIDEO_CAMERAS))
        self.assertTrue(full[1]["crossing_in_clip"])
        self.assertGreaterEqual(full[1]["inspection_seconds"], 0)
        self.assertEqual(finalize.call_count, 2)
        model.predict.assert_called_once()
        for cap in caps:
            cap.read.assert_called_once()
        self.assertEqual(list(run(False)), [1])
        caps[0].set.return_value = False
        self.assertEqual(run(False)[1]["status"], "INCOMPLETE")
        self.assertEqual(model.predict.call_count, 2)


if __name__ == "__main__":
    unittest.main()
