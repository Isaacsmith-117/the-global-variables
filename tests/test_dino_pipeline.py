import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

from src.scripts.modular_pipeline import orchestrator
from src.scripts.modular_pipeline import m1_video_parser as video_parser
from src.scripts.modular_pipeline.m1_video_parser import bottle_table_row
from src.scripts.modular_pipeline.station_decision import station_decision


def selected(tare=10.7, approval="2025", visual="OK"):
    return {"status": visual, "ocr_fields": {
        "tare_kg": {"status": "accepted", "value": tare},
        "approval_until_date": {"status": "accepted", "value": approval},
    }}


class StationDecisionTests(unittest.TestCase):
    def test_fill_requires_usable_fields_and_known_inspection_year(self):
        self.assertEqual(station_decision(selected(), True, 2025)["station_action"], "FILL")
        for p, year in [(selected(4.9), 2025), (selected(approval="2041"), 2025),
                        (selected(approval="2025-13"), 2025), (selected(), None)]:
            with self.subTest(p=p, year=year):
                result = station_decision(p, True, year)
                self.assertEqual(result["station_action"], "PUSH")
                self.assertFalse(result["inspection_complete"])

    def test_rejection_reports_all_known_causes_and_uncertainty(self):
        p = selected(approval="2024", visual="NOK")
        p["ocr_fields"]["tare_kg"] = {"status": "ambiguous", "value": None}
        result = station_decision(p, True, 2025)
        self.assertEqual(result["station_action"], "PUSH")
        self.assertFalse(result["inspection_complete"])
        self.assertFalse(result["approval_valid"])
        self.assertEqual(result["tare_status"], "ambiguous")
        self.assertEqual(result["decision_messages"], [
            "Visual inspection NOK. Manual review required.",
            "Tare could not be verified. Manual reading required.",
            "Certification expired. OCR read 2024.",
        ])

    def test_expired_approval_can_be_a_complete_inspection(self):
        result = station_decision(selected(approval="2024-10"), True, 2025)
        self.assertTrue(result["inspection_complete"])
        self.assertEqual(result["visual_status"], "OK")
        self.assertEqual(result["station_action"], "PUSH")

    def test_partial_triplet_stays_incomplete_and_keeps_matching_error(self):
        result = station_decision({"status": "INCOMPLETE", "error": "Missing front crossing."}, True, 2025)
        self.assertEqual(result["station_action"], "PUSH")
        self.assertEqual(result["final_status"], "INCOMPLETE")
        self.assertIn("Missing front crossing.", result["decision_messages"])
        self.assertEqual((result["tare_status"], result["approval_status"]), ("missing", "missing"))

    def test_visual_only_positive_is_actionable_but_ok_cannot_clear_station(self):
        self.assertEqual(station_decision({"status": "NOK"}, False, None)["station_action"], "PUSH")
        result = station_decision({"status": "OK"}, False, None)
        self.assertEqual(result["visual_status"], "OK")
        self.assertIsNone(result["station_action"])
        self.assertFalse(result["inspection_complete"])


class DinoPipelineTests(unittest.TestCase):
    def test_latest_card_waits_for_results_and_stays_until_next(self):
        first = {"bottle_id": 1, "ready_frame": 2, **station_decision(selected(approval="2024"), True, 2025)}
        second = {"bottle_id": 2, "ready_frame": 5, **station_decision(selected(), True, 2025)}
        predictions = {1: first, 2: second}
        grid = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch.object(video_parser.cv2, "putText") as text, patch.object(video_parser.cv2, "rectangle") as rectangle:
            video_parser.draw_latest_bottle(grid, predictions, 1, 0)
            text.assert_not_called()
            for frame, expected in ((2, "Bottle 1  |  Action: PUSH"),
                                    (4, "Bottle 1  |  Action: PUSH"),
                                    (5, "Bottle 2  |  Action: FILL")):
                text.reset_mock()
                video_parser.draw_latest_bottle(grid, predictions, frame, 0)
                self.assertEqual(text.call_args_list[0].args[1], expected)
                left, top = rectangle.call_args.args[1]
                right, bottom = rectangle.call_args.args[2]
                self.assertEqual(left + right, grid.shape[1])
                self.assertEqual(top + bottom, grid.shape[0])

    def test_video_uses_station_colors_without_crossing_lines_or_ocr_column(self):
        captures = []
        for _ in range(3):
            capture = Mock()
            capture.get.return_value = 90
            capture.read.return_value = (True, np.zeros((90, 160, 3), dtype=np.uint8))
            captures.append(capture)
        rows = pd.DataFrame([[1, 10, 10, 30, 70, 0.9], [2, 40, 10, 60, 70, 0.9]],
                            columns=["track_id", "x1", "y1", "x2", "y2", "conf"])
        prepared = {"captures": captures, "fps": 1, "widths": [160] * 3, "offsets": [0] * 3,
                    "boxes": [{frame: rows for frame in range(3)} for _ in range(3)],
                    "global_ids": [{1: 1, 2: 2} for _ in range(3)],
                    "crossed_at": [{1: 0, 2: 0} for _ in range(3)], "start": 0, "end": 3}
        predictions = {
            1: {"bottle_id": 1, "ready_frame": 1, "status": "OK",
                **station_decision(selected(approval="2024"), True, 2025)},
            2: {"bottle_id": 2, "ready_frame": 2, "status": "NOK",
                **station_decision(selected(), True, 2025)},
        }
        args = SimpleNamespace(start_seconds=0, seconds=None, _predictor=None, dino_reference="model",
                               classifier=None, binary_classifier=None, no_display=True)
        writer = Mock()
        writer.isOpened.return_value = True
        frames = []
        writer.write.side_effect = lambda frame: frames.append(frame.copy())
        original_put_text = cv2.putText
        texts = []

        def capture_text(image, text, *args, **kwargs):
            texts.append(text)
            return original_put_text(image, text, *args, **kwargs)

        with (patch.object(video_parser.cv2, "VideoWriter", return_value=writer),
              patch.object(video_parser.cv2, "line") as line,
              patch.object(video_parser.cv2, "putText", side_effect=capture_text)):
            video_parser.VideoParser().render([Path("a.mp4"), Path("b.mp4"), Path("c.mp4")],
                                             prepared, predictions, Path("."), args)
        line.assert_not_called()
        self.assertNotIn("OCR", texts)
        self.assertEqual(tuple(frames[0][40, 40]), video_parser.GREY)
        self.assertEqual(tuple(frames[1][40, 40]), (70, 70, 255))
        self.assertEqual(tuple(frames[1][40, 160]), video_parser.GREY)
        self.assertEqual(tuple(frames[2][40, 160]), (60, 220, 70))

    def test_cli_rejects_incomplete_assets_and_conflicting_modes_before_opening_videos(self):
        assets = ["--dino-reference", "reference.npz", "--dino-weights", "encoder.pth", "--dino-source", "."]
        for flags, message in (
            (assets[:2], "together"),
            (assets, "requires --camera-offsets"),
            ([*assets, "--classifier", "legacy.pt"], "either the DINO or checkpoint-based"),
        ):
            with self.subTest(flags=flags):
                with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stop:
                    orchestrator.main(flags)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn(message, errors.getvalue())

    def test_native_cli_uses_one_visual_result_in_video_json_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            videos = []
            for n, camera in enumerate(orchestrator.VIDEO_CAMERAS, start=1):
                video = root / f"{camera}.mp4"
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 23, (64, 48))
                self.assertTrue(writer.isOpened())
                with video.with_suffix(".csv").open("w", newline="") as stream:
                    rows = csv.writer(stream)
                    rows.writerow(("frame", "track_id", "x1", "y1", "x2", "y2", "conf"))
                    for frame in range(48):
                        writer.write(np.full((48, 64, 3), n * 40, dtype=np.uint8))
                        rows.writerow((frame, n, frame, 4, frame + 12, 42, 0.99))
                writer.release()
                videos.append(str(video))
            model = root / "model.bin"
            model.touch()
            target = root / "result"
            args = ["--weights", str(model), "--videos", *videos, "--tracks-dir", str(root),
                    "--dino-reference", str(model), "--dino-weights", str(model), "--dino-source", str(root),
                    "--camera-offsets", "0", "0", "0", "--device", "cpu", "--no-display"]
            with patch("src.scripts.modular_pipeline.dino_classifier.DinoBottleClassifier") as factory:
                classifier = factory.return_value
                classifier.predict.return_value = {"bottle_id": 1, "status": "OK", "reasons": [],
                                                   "decision_source": "dino_nearest_mean",
                                                   "dino_nok_votes": 3, "dino_total_votes": 20}
                orchestrator.main([*args, "--output", str(target)])
                classifier.warmup.assert_called_once_with()
                classifier.predict.assert_called_once()
            summary = json.loads((target / "predictions.json").read_text())
            self.assertEqual(summary["station_mode"], "visual_only")
            prediction, = summary["predictions"]
            with (target / "bottles.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(bottle_table_row(prediction), ("-", "OK", "-", "-", "not_checked"))
            self.assertEqual(row["visual_status"], prediction["status"])
            self.assertEqual(row["station_action"], "")
            self.assertEqual(json.loads(row["decision_messages"]), prediction["decision_messages"])
            self.assertEqual(int(row["dino_nok_votes"]), 3)
            self.assertGreater(float(row["inspection_seconds"]), 0)
            capture = cv2.VideoCapture(str(target / "output.mp4"))
            self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 48)
            capture.release()

            config = orchestrator.load_selection()
            for limits in config["fields"].values():
                limits.update(min_ocr_confidence=0.7, min_field_confidence=0.7, min_margin=0.1)
            config_path = root / "selection.json"
            config_path.write_text(json.dumps(config))
            target = root / "with_ocr"
            observations = [{"field": name, "value": value, "field_confidence": 0.9,
                             "ocr_confidence": 0.9, "box": [1, 1, 5, 5], "source": "field_region"}
                            for name, value in (("tare_kg", 10.7), ("approval_until_date", "2025"))]
            with (patch("src.scripts.modular_pipeline.dino_classifier.DinoBottleClassifier", return_value=classifier),
                  patch.object(orchestrator, "BottleOCR") as reader):
                reader.return_value.selection = config
                reader.return_value.read.return_value = {"readings": [], "fields": {}, "candidates": observations}
                orchestrator.main([*args, "--output", str(target), "--ocr", "--ocr-selection-config",
                                   str(config_path), "--inspection-year", "2025", "--seconds", "1.8"])
                self.assertEqual(reader.return_value.read.call_count, 3)
            summary = json.loads((target / "predictions.json").read_text())
            prediction, = summary["predictions"]
            with (target / "bottles.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(bottle_table_row(prediction), ("FILL", "OK", "10.7", "2025", "accepted"))
            self.assertEqual(prediction["station_action"], row["station_action"])
            self.assertEqual(json.loads(row["decision_messages"]), prediction["decision_messages"])
            self.assertTrue(prediction["inspection_complete"])
            self.assertEqual(prediction["decision_messages"], ["Visual and OCR checks passed."])
            self.assertGreaterEqual(summary["inspection_elapsed_seconds"], prediction["inspection_seconds"])
