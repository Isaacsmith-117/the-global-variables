import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

from src.scripts.modular_pipeline.video_parser.video_parser import VIDEO_CAMERAS, VideoParser, match_crossings, synchronize_crossings
from src.scripts.modular_pipeline.orchestrator import inspect_crossings


class CalibratedMatchingTests(unittest.TestCase):
    def test_middle_camera_omissions_with_equal_counts(self):
        # Clock offsets have already been verified for this recording. The left
        # camera missed bottle two, and the right camera missed bottle three.
        events = [[(11, 100), (13, 300), (14, 400)],
                  [(21, 88), (22, 188), (24, 388)],
                  [(31, 71), (32, 171), (33, 271), (34, 371)]]
        passages = match_crossings(events, [0, -12, -29])
        self.assertEqual([p.status for p in passages],
                         ["matched", "missing_camera", "missing_camera", "matched"])
        self.assertEqual([[track for _, track, _ in p.observations] for p in passages],
                         [[11, 21, 31], [22, 32], [13, 33], [14, 24, 34]])
        # Remove a different middle bottle from front too: even all-equal counts
        # cannot justify pairing by ordinal. No complete triplets are invented.
        events[2].pop(0)
        passages = match_crossings(events, [0, -12, -29])
        self.assertEqual([p.status for p in passages],
                         ["missing_camera", "missing_camera", "missing_camera", "matched"])

    def test_ties_overlapping_windows_and_later_recovery(self):
        events = [[(1, 100), (2, 116), (3, 400)], [(4, 108), (5, 401)], [(6, 113), (7, 399)]]
        passages = match_crossings(events, [0, 0, 0])
        self.assertEqual([p.status for p in passages], ["ambiguous"] * 4 + ["matched"])
        self.assertEqual(sorted(track for p in passages for _, track, _ in p.observations), list(range(1, 8)))
        chain = [[(1, 10)], [(2, 24)], [(3, 38)]]
        self.assertEqual([p.status for p in match_crossings(chain, [0, 0, 0])], ["ambiguous"] * 3)

    def test_tolerance_and_empty_camera(self):
        self.assertEqual(match_crossings([[(1, 10)], [(2, 25)], [(3, 17)]], [0, 0, 0])[0].status, "matched")
        self.assertEqual(match_crossings([[], [(1, 25)], [(2, 25)]], [0, 0, 0])[0].status, "missing_camera")
        with self.assertRaisesRegex(ValueError, "relative"):
            match_crossings([[], [], []], [1, 2, 3])

    def test_automatic_offsets_require_consistent_complete_sequences(self):
        clean = [[(11, 100), (12, 250), (13, 400)],
                 [(21, 88), (22, 237), (23, 388)],
                 [(31, 71), (32, 221), (33, 371)]]
        offsets, passages = synchronize_crossings(clean)
        self.assertEqual(offsets, [0, -12, -29])
        self.assertTrue(all(p.status == "matched" for p in passages))
        clean[1][1] = (22, 320)
        with self.assertRaisesRegex(ValueError, "--camera-offsets"):
            synchronize_crossings(clean)
        clean[1].pop(1)
        with self.assertRaisesRegex(ValueError, "--camera-offsets"):
            synchronize_crossings(clean)

    def test_overlay_ids_follow_the_match_after_a_missed_crossing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "weights.pt"
            weights.touch()
            videos = []
            for camera, offsets in zip(VIDEO_CAMERAS, [[0, 200], [0, 100, 200], [0, 100, 200]]):
                video = root / f"{camera}.mp4"
                video.touch()
                videos.append(video)
                rows = [(start + i, track, i * 2, 0, i * 2 + 10, 20, .9)
                        for track, start in enumerate(offsets, start=1) for i in range(50)]
                pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf"]).to_csv(
                    video.with_suffix(".csv"), index=False)
            cap = Mock()
            cap.get.side_effect = {cv2.CAP_PROP_FRAME_WIDTH: 100, cv2.CAP_PROP_FPS: 20,
                                   cv2.CAP_PROP_FRAME_COUNT: 300}.__getitem__
            with patch("src.scripts.modular_pipeline.video_parser.video_parser.cv2.VideoCapture", return_value=cap):
                with self.assertRaisesRegex(SystemExit, "--camera-offsets"):
                    VideoParser().prepare(weights, videos, root, tracks_dir=root)
                data = VideoParser().prepare(weights, videos, root, tracks_dir=root, camera_offsets=[0, 0, 0])
                with self.assertRaisesRegex(SystemExit, "distinct source"):
                    VideoParser().prepare(weights, [videos[0]] * 3, root)
            self.assertEqual(data["global_ids"], [{1: 1, 2: 3}, {1: 1, 2: 2, 3: 3}, {1: 1, 2: 2, 3: 3}])
            self.assertEqual([p.status for p in data["passages"]], ["matched", "missing_camera", "matched"])

    def test_terminal_retained_on_full_run_and_omitted_on_earlier_clip(self):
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

        def run(full):
            return inspect_crossings(model, caps, tracks, events, offsets, 0, 50, passages=passages,
                                     include_outside=full)

        full = run(True)
        self.assertEqual(list(full), [1, 2])
        self.assertEqual(full[2]["matching_status"], "missing_camera")
        self.assertEqual(full[2]["crossings"], {"front": {"track_id": 40, "frame": 200}})
        self.assertEqual((full[2]["status"], full[2]["ready_frame"]), ("INCOMPLETE", 204))
        self.assertFalse(full[2]["crossing_in_clip"])
        self.assertEqual(set(full[1]["crops"]), set(VIDEO_CAMERAS))
        self.assertTrue(full[1]["crossing_in_clip"])
        model.predict.assert_called_once()
        for cap in caps:
            cap.read.assert_called_once()
        self.assertEqual(list(run(False)), [1])
        caps[0].set.return_value = False
        self.assertEqual(run(False)[1]["status"], "INCOMPLETE")
        self.assertEqual(model.predict.call_count, 2)


if __name__ == "__main__":
    unittest.main()
