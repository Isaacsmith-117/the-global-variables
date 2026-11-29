from pathlib import Path
import tempfile
import unittest

import pandas as pd
from src.scripts.modular_pipeline import m3_ocr, orchestrator


class ModularOcrLimitsTests(unittest.TestCase):
    def test_readers_share_the_recording_ranges(self):
        for field, accepted, rejected in (
            ("tare_kg", ["5", "10.8", "25"], ["4.99", "25.01", "49.0"]),
            ("approval_until_date", ["2000", "12/2040"], ["1999", "2090", "2030-02-30"]),
        ):
            for text in accepted:
                self.assertIsNotNone(m3_ocr.parse_value(field, text))
            for text in rejected:
                self.assertIsNone(m3_ocr.parse_value(field, text))

    def test_invalid_stored_candidate_cannot_win_and_remains_in_evidence(self):
        limits = {"min_field_confidence": 0.5, "min_ocr_confidence": 0.5, "min_margin": 0.1}
        config = {"alpha": 0.5, "fields": {"tare_kg": limits, "approval_until_date": limits}}

        def candidate(field, value, confidence):
            return {"field": field, "value": value, "text": str(value),
                    "field_confidence": confidence, "ocr_confidence": confidence}

        candidates = [candidate("tare_kg", 49.0, 0.99),
                      candidate("approval_until_date", "2030", 0.95)]
        for expected, rival in ((None, []), (10.8, [candidate("tare_kg", 10.8, 0.8)])):
            views = {"front": {"candidates": candidates + rival}}
            fields = m3_ocr.select_fields(views, config)
            self.assertEqual(fields["tare_kg"]["value"], expected)
            invalid = next(row for row in fields["tare_kg"]["alternatives"] if row["value"] == 49.0)
            self.assertFalse(invalid["qualified"])
            self.assertEqual(invalid["rejection_reason"], "out_of_range")
            self.assertEqual(invalid["observations"][0]["text"], "49.0")
            decision = orchestrator.make_final_decision({"status": "OK", "ocr_fields": fields}, 2025)
            self.assertEqual(decision["final_status"], "INCOMPLETE" if expected is None else "OK")

    def test_default_selection_config_is_in_pipeline_config_and_isolated_per_call(self):
        config = m3_ocr.load_selection()
        config["fields"]["tare_kg"]["min_margin"] = 0.2
        self.assertIsNone(m3_ocr.load_selection()["fields"]["tare_kg"]["min_margin"])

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
