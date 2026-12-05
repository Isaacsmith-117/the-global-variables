import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.scripts.modular_pipeline.gt_evaluator import evaluate


class GroundTruthAlignmentTests(unittest.TestCase):
    def export(self, references, predictions):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, bottles = folder / "reference.xlsx", folder / "bottles.csv"
            pd.DataFrame(references).to_excel(source, index=False)
            pd.DataFrame(predictions).to_csv(bottles, index=False)
            output = evaluate(source, bottles, folder / "results.xlsx")
            rows = pd.read_excel(output, sheet_name="Results", keep_default_na=False)
            return list(zip(rows.match_method, rows.station_action_prediction))

    def test_reserve_stronger_matches_before_fallbacks(self):
        references = [
            {"id": 7, "Time": "2026-01-01 10:00:00"},
            {"id": 8, "Time": "2026-01-01 10:00:02"},
            {"id": 9, "Sequence": "A"},
        ]
        predictions = [
            {"bottle_id": 7, "sequence": "A", "station_action": "PUSH"},
            {"bottle_id": 8, "time_seconds": 0, "station_action": "FILL"},
        ]
        self.assertEqual(self.export(references, predictions), [
            ("unmatched_reference", ""), ("bottle_id", "FILL"), ("sequence", "PUSH")])

    def test_duplicate_exact_keys_and_competing_timestamps_remain_unmatched(self):
        references = [{"id": 7}, {"Time": "2026-01-01 10:00:00"},
                      {"Time": "2026-01-01 10:00:00"}]
        predictions = [{"bottle_id": 7, "station_action": "PUSH"},
                       {"bottle_id": 7, "station_action": "FILL"},
                       {"time_seconds": 0, "station_action": "PUSH"}]
        self.assertEqual(self.export(references, predictions), [
            ("unmatched_reference", ""), ("unmatched_reference", ""), ("unmatched_reference", ""),
            ("unmatched_prediction", "PUSH"), ("unmatched_prediction", "FILL"),
            ("unmatched_prediction", "PUSH")])

    def test_stronger_conflicting_sequence_blocks_both_weaker_joins(self):
        references = [{"id": 1, "Sequence": "A", "Time": "2026-01-01 10:00:00"}]
        predictions = [{"bottle_id": 1, "sequence": "B", "station_action": "PUSH", "time_seconds": 0}]
        self.assertEqual(self.export(references, predictions),
                         [("unmatched_reference", ""), ("unmatched_prediction", "PUSH")])

    def test_different_text_keys_and_ambiguous_clock_window_do_not_create_matches(self):
        references = [{"id": "CYL-12"}, {"Time": "2026-01-01 10:00:00"}]
        predictions = [{"bottle_id": "CYL12", "station_action": "FILL"},
                       {"time_seconds": 0.5, "station_action": "FILL"},
                       {"time_seconds": 1.5, "station_action": "PUSH"}]
        self.assertEqual(self.export(references, predictions), [
            ("unmatched_reference", ""), ("unmatched_reference", ""),
            ("unmatched_prediction", "FILL"), ("unmatched_prediction", "FILL"),
            ("unmatched_prediction", "PUSH")])
