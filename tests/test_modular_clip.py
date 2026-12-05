import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

from src.scripts.modular_pipeline.video_parser import video_parser
from src.scripts.modular_pipeline import orchestrator


class ModularClipTests(unittest.TestCase):
    def test_nonzero_start_and_early_quit_keep_actual_counts_and_full_inspections(self):
        self.check_early_quit(selective=False)

    def test_quit_after_crossing_before_last_ocr_frame_excludes_decision(self):
        self.check_early_quit(selective=True)

    def check_early_quit(self, selective):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "weights.pt"
            weights.touch()
            videos = []
            for camera in video_parser.VIDEO_CAMERAS:
                video = root / f"{camera}.mp4"
                video.touch()
                videos.append(str(video))
                rows = [(start + i, track, i * 4 - 6, 4, i * 4 + 6, 35, 0.9)
                        for track, start in [(1, 20), (2, 62)] for i in range(40)]
                pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf"]).to_csv(
                    video.with_suffix(".csv"), index=False)
            cap = Mock()
            cap.get.side_effect = {cv2.CAP_PROP_FRAME_WIDTH: 160, cv2.CAP_PROP_FRAME_HEIGHT: 80,
                                   cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_COUNT: 104}.__getitem__
            cap.read.return_value = True, np.zeros((80, 160, 3), dtype=np.uint8)
            model = Mock()
            model.predict.side_effect = lambda views, bottle_id: {"status": "OK", "reasons": []}
            reader = Mock()
            reader.field_reader.models.backend = "test"
            reader.read_passage.side_effect = lambda crops, boxes, frames: {
                "ocr_status": "complete", "ocr_last_frame": boxes["front"]["frame"] + 3
            }
            optical_args = ["--ocr", str(root)] if selective else []
            with (patch.object(orchestrator.BottleOCR, "from_directory", return_value=reader),
                  patch.object(cv2, "VideoCapture", return_value=cap), patch.object(cv2, "VideoWriter") as writer,
                  patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", return_value=ord("q")),
                  patch.object(cv2, "line") as draw_line,
                  patch.object(cv2, "destroyAllWindows"),
                  patch.object(orchestrator, "DinoBottleClassifier", return_value=model)):
                orchestrator.main(["--videos", *videos, "--weights", str(weights),
                                   "--dino-reference", str(weights), "--dino-weights", str(weights),
                                   "--dino-source", str(root),
                                   "--tracks-dir", str(root), "--output", str(root / "out"),
                                   "--start-seconds", "4", "--seconds", "5", "--device", "cpu", *optical_args])
            writer.return_value.write.assert_called_once()
            draw_line.assert_not_called()
            self.assertEqual(model.predict.call_count, 2)
            result = json.loads((root / "out/predictions.json").read_text())
            self.assertEqual((result["start_frame"], result["end_frame"], result["requested_end_frame"]), (40, 41, 90))
            if selective:
                self.assertGreater(result["predictions"][0]["ocr_last_frame"], result["end_frame"])
            self.assertEqual(result["counts"], {"OK": 0 if selective else 1, "NOK": 0, "INCOMPLETE": 0})
            self.assertEqual([(p["ready_frame"], p["crossing_in_clip"]) for p in result["predictions"]],
                             [(40, not selective), (82, False)])
            with (root / "out/bottles.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["matching_status"], r["crossing_in_clip"]) for r in rows],
                             [("matched", str(not selective)), ("matched", "False")])

    def test_empty_csv_preserves_matching_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = orchestrator.export_bottle_csv(folder, {})
            with path.open() as f:
                self.assertEqual(csv.DictReader(f).fieldnames[-2:], ["matching_status", "crossing_in_clip"])


if __name__ == "__main__":
    unittest.main()
