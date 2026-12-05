from pathlib import Path
import tempfile
import unittest

import pandas as pd
from src.scripts.modular_pipeline.ocr import ocr
from src.scripts.modular_pipeline import orchestrator


class ModularOcrLimitsTests(unittest.TestCase):
    def test_readers_share_the_recording_ranges(self):
        for field, accepted, rejected in (
            ("tare_kg", ["5", "10.8", "25"], ["4.99", "25.01", "49.0"]),
            ("approval_until_date", ["2000", "12/2040"], ["1999", "2090", "2030-02-30"]),
        ):
            for text in accepted:
                self.assertIsNotNone(ocr.parse_value(field, text))
            for text in rejected:
                self.assertIsNone(ocr.parse_value(field, text))

    def test_cached_acceptance_is_checked_and_csv_uses_the_recorded_year(self):
        def status(tare, year):
            return {"bottle_id": 1, "status": "OK", "ready_frame": 1, "ocr_fields": {
                "tare_kg": {"status": "accepted", "value": tare},
                "approval_until_date": {"status": "accepted", "value": year},
            }}
        for tare, year in ((49.0, "2030"), (10.8, "2090"), (10.8, "2031-02-30")):
            self.assertEqual(orchestrator.make_final_decision(status(tare, year), 2025)["final_status"], "INCOMPLETE")
        row = status(10.8, "2021")
        row.update(orchestrator.make_final_decision(row, 2020))
        with tempfile.TemporaryDirectory() as folder:
            path = orchestrator.export_bottle_csv(Path(folder), {1: row})
            self.assertEqual(pd.read_csv(path).iloc[0]["status"], "OK")
