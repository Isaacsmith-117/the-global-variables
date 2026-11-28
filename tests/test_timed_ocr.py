import io
import time
import unittest
from contextlib import redirect_stderr
from threading import Event
from unittest.mock import Mock

from src.scripts import ocr_selection
from src.scripts.modular_pipeline import m3_ocr, orchestrator
from src.scripts.modular_pipeline.station_decision import station_decision
from src.scripts.modular_pipeline.timed_ocr import TimedOCR


class TimedOCRTests(unittest.TestCase):
    def test_timeout_cannot_clear_station_or_supply_the_next_bottle(self):
        reader = Mock()
        worker = TimedOCR(reader)
        release = Event()
        self.addCleanup(worker.close)
        self.addCleanup(release.set)

        def read(crops, boxes, *, can_retry):
            if crops == "first":
                release.wait(2)
            return {}, {"tare_kg": {"status": "accepted", "value": crops}}

        reader.read_bottle.side_effect = read
        worker.budget_seconds = .05
        first = worker.inspect("first", {}, time.perf_counter())
        self.assertEqual(first["ocr_status"], "timeout")
        self.assertEqual(station_decision(dict(first, status="OK"), True, 2025)["station_action"], "PUSH")

        busy = worker.inspect("second", {}, time.perf_counter())
        self.assertEqual(busy["ocr_status"], "timeout")
        self.assertEqual(reader.read_bottle.call_count, 1)
        release.set()
        worker.budget_seconds = 2
        third = worker.inspect("third", {}, time.perf_counter())
        self.assertEqual(third["ocr_fields"]["tare_kg"]["value"], "third")
        self.assertEqual(reader.read_bottle.call_count, 2)

    def test_elapsed_crop_and_visual_time_reduce_remaining_budget(self):
        reader = Mock()
        worker = TimedOCR(reader)
        self.addCleanup(worker.close)
        result = worker.inspect({}, {}, time.perf_counter() - 4)
        self.assertEqual(result["ocr_status"], "timeout")
        reader.read_bottle.assert_not_called()

    def test_legacy_flags_and_reselection_remain_separate(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            orchestrator.main(["--ocr", "--fast-ocr", "."])
        with self.assertRaisesRegex(SystemExit, "require --ocr"):
            orchestrator.main(["--fast-ocr", ".", "--ocr-fields", "legacy.pt"])
        for reselect in (ocr_selection.reselect, m3_ocr.reselect):
            with self.assertRaisesRegex(ValueError, "Fast OCR"):
                reselect({"ocr_reader": "ppocr_v6_small", "predictions": []}, {})
