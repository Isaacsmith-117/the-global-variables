import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.scripts.modular_pipeline import orchestrator
from scripts.modular_pipeline.video_parser.video_parser import bottle_table_row


def selected(tare=10.7, approval="2025", visual="OK"):
    return {"status": visual, "ocr_fields": {
        "tare_kg": {"status": "accepted", "value": tare},
        "approval_until_date": {"status": "accepted", "value": approval},
    }}


class StationDecisionTests(unittest.TestCase):
    def test_fill_requires_usable_fields_and_known_inspection_year(self):
        decide = lambda p, year: orchestrator.make_final_decision(
            p, year, ocr_enabled=True, station_mode=True)
        self.assertEqual(decide(selected(), 2025)["station_action"], "FILL")
        for p, year in [(selected(4.9), 2025), (selected(approval="2041"), 2025),
                        (selected(approval="2025-13"), 2025), (selected(), None)]:
            with self.subTest(p=p, year=year):
                result = decide(p, year)
                self.assertEqual(result["station_action"], "PUSH")
                self.assertFalse(result["inspection_complete"])

    def test_rejection_reports_all_known_causes_and_uncertainty(self):
        p = selected(approval="2024", visual="NOK")
        p["ocr_fields"]["tare_kg"] = {"status": "ambiguous", "value": None}
        result = orchestrator.make_final_decision(p, 2025, ocr_enabled=True, station_mode=True)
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
        result = orchestrator.make_final_decision(
            selected(approval="2024-10"), 2025, ocr_enabled=True, station_mode=True)
        self.assertTrue(result["inspection_complete"])
        self.assertEqual(result["visual_status"], "OK")
        self.assertEqual(result["station_action"], "PUSH")

    def test_partial_triplet_stays_incomplete_and_keeps_matching_error(self):
        result = orchestrator.make_final_decision(
            {"status": "INCOMPLETE", "error": "Missing front crossing."},
            2025, ocr_enabled=True, station_mode=True)
        self.assertEqual(result["station_action"], "PUSH")
        self.assertEqual(result["final_status"], "INCOMPLETE")
        self.assertIn("Missing front crossing.", result["decision_messages"])
        self.assertEqual((result["tare_status"], result["approval_status"]), ("missing", "missing"))

    def test_visual_only_positive_is_actionable_but_ok_cannot_clear_station(self):
        self.assertEqual(orchestrator.make_final_decision(
            {"status": "NOK"}, None, station_mode=True)["station_action"], "PUSH")
        result = orchestrator.make_final_decision({"status": "OK"}, None, station_mode=True)
        self.assertEqual(result["visual_status"], "OK")
        self.assertIsNone(result["station_action"])
        self.assertFalse(result["inspection_complete"])


class DinoPipelineTests(unittest.TestCase):
    def test_cli_rejects_incomplete_assets_and_conflicting_modes_before_opening_videos(self):
        assets = ["--dino-reference", "reference.npz", "--dino-weights", "encoder.pth", "--dino-source", "."]
        for flags, message in (
            (assets[:2], "together"),
            ([*assets, "--classifier", "legacy.pt"], "unrecognized arguments: --classifier"),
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
                    "--device", "cpu", "--no-display"]
            with patch("src.scripts.modular_pipeline.orchestrator.DinoBottleClassifier") as factory:
                classifier = factory.return_value
                classifier.predict.return_value = {"bottle_id": 1, "status": "OK", "reasons": [],
                                                   "decision_source": "dino_nearest_mean",
                                                   "dino_nok_votes": 3, "dino_total_votes": 20}
                orchestrator.main([*args, "--output", str(target)])
                classifier.warmup.assert_called_once_with()
                classifier.predict.assert_called_once()
            summary = json.loads((target / "predictions.json").read_text())
            self.assertEqual(summary["station_mode"], "visual_only")
            self.assertEqual(summary["offsets"], [0, 0, 0])
            prediction, = summary["predictions"]
            with (target / "bottles.csv").open() as stream:
                reader = csv.DictReader(stream)
                row, = reader
            self.assertNotIn("visual_reasons", reader.fieldnames)
            self.assertEqual(bottle_table_row(prediction), ("-", "OK", "-", "-"))
            self.assertEqual(row["visual_status"], prediction["status"])
            self.assertEqual(row["station_action"], "")
            self.assertEqual(json.loads(row["decision_messages"]), prediction["decision_messages"])
            self.assertEqual(int(row["dino_nok_votes"]), 3)
            self.assertGreater(float(row["inspection_seconds"]), 0)
            capture = cv2.VideoCapture(str(target / "output.mp4"))
            self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 48)
            capture.release()

            ocr_model_dir = root / "fast-ocr"
            ocr_model_dir.mkdir()
            target = root / "with_ocr"
            views = {camera: {"image_size": [64, 48], "proposals": [], "readings": [], "candidates": []}
                     for camera in orchestrator.VIDEO_CAMERAS}
            fields = {
                "tare_kg": {"status": "accepted", "value": 10.7},
                "approval_until_date": {"status": "accepted", "value": "2025"},
            }
            with (patch("src.scripts.modular_pipeline.orchestrator.DinoBottleClassifier", return_value=classifier),
                  patch.object(orchestrator.BottleOCR, "from_directory") as reader_factory):
                reader = reader_factory.return_value
                reader.read_passage.return_value = {"ocr": views, "ocr_fields": fields}
                reader.field_reader.models.backend = "cpu"
                orchestrator.main([*args, "--output", str(target), "--ocr", str(ocr_model_dir),
                                   "--inspection-year", "2025", "--seconds", "1.8",
                                   "--camera-offsets", "0", "0", "0"])
                reader_factory.assert_called_once_with(ocr_model_dir)
                self.assertEqual(reader.read_passage.call_count, 1)
            summary = json.loads((target / "predictions.json").read_text())
            self.assertEqual(summary["ocr_model_dir"], str(ocr_model_dir))
            self.assertEqual(summary["ocr_reader"], "selective")
            self.assertEqual(summary["ocr_backend"], "cpu")
            self.assertNotIn("ocr_selection", summary)
            self.assertNotIn("ocr_fields", summary)
            prediction, = summary["predictions"]
            with (target / "bottles.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(bottle_table_row(prediction), ("FILL", "OK", "10.7", "2025"))
            self.assertEqual(prediction["station_action"], row["station_action"])
            self.assertEqual(json.loads(row["decision_messages"]), prediction["decision_messages"])
            self.assertTrue(prediction["inspection_complete"])
            self.assertEqual(prediction["decision_messages"], ["Visual and OCR checks passed."])
            self.assertGreaterEqual(summary["inspection_elapsed_seconds"], prediction["inspection_seconds"])
