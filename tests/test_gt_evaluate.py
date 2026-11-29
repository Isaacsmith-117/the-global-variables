import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from src.scripts.modular_pipeline.gt_evaluate import evaluate


class GroundTruthMatchingTests(unittest.TestCase):
    def test_results_workbook_stripes_ground_truth_and_prediction_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ground_truth_path = root / "ground_truth.xlsx"
            bottles_path = root / "bottles.csv"
            output_path = root / "results.xlsx"

            pd.DataFrame([
                {"id": "gt-1", "label": "OK", "Time": "2025-01-01 00:00:01"},
                {"id": "gt-2", "label": "NOK", "Time": "2025-01-01 00:00:02"},
            ]).to_excel(ground_truth_path, index=False)
            pd.DataFrame([
                {"bottle_id": "gt-1", "status": "OK"},
                {"bottle_id": "gt-2", "status": "NOK"},
            ]).to_csv(bottles_path, index=False)

            evaluate(ground_truth_path, bottles_path, output_path)
            workbook = load_workbook(output_path)
            worksheet = workbook["Results"]

            self.assertEqual(worksheet.auto_filter.ref, "A1:E3")
            self.assertEqual(len(worksheet.conditional_formatting), 2)
            self.assertEqual(
                [str(rule.sqref) for rule in worksheet.conditional_formatting],
                ["A2:C3", "D2:E3"],
            )
            for conditional_range in worksheet.conditional_formatting:
                rule, = worksheet.conditional_formatting[conditional_range]
                self.assertIsNone(rule.dxf.fill.patternType)
                self.assertEqual(rule.dxf.fill.bgColor.rgb[:2], "FF")
            self.assertEqual(worksheet["A1"].fill.fgColor.rgb, "004472C4")
            self.assertEqual(worksheet["D1"].fill.fgColor.rgb, "00548235")
            workbook.close()

    def test_sequence_values_are_ignored_and_timestamp_is_used_after_id_misses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ground_truth_path = root / "ground_truth.xlsx"
            bottles_path = root / "bottles.csv"
            output_path = root / "results.xlsx"

            pd.DataFrame([{
                "id": "unknown",
                "Sequence": "same-sequence",
                "Time": "2025-01-01 00:00:10",
            }]).to_excel(ground_truth_path, index=False)
            pd.DataFrame([
                {"bottle_id": "other-a", "Sequence": "same-sequence",
                 "timestamp": "2025-01-01 00:00:20", "status": "wrong-time"},
                {"bottle_id": "other-b", "Sequence": "different-sequence",
                 "timestamp": "2025-01-01 00:00:10", "status": "nearest-time"},
            ]).to_csv(bottles_path, index=False)

            evaluate(ground_truth_path, bottles_path, output_path, time_tolerance=1)
            result = pd.read_excel(output_path)

            self.assertEqual(result.loc[0, "status_prediction"], "nearest-time")

    def test_matching_id_takes_precedence_over_a_closer_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ground_truth_path = root / "ground_truth.xlsx"
            bottles_path = root / "bottles.csv"
            output_path = root / "results.xlsx"

            pd.DataFrame([{
                "id": "match-id",
                "Time": "2025-01-01 00:00:10",
            }]).to_excel(ground_truth_path, index=False)
            pd.DataFrame([
                {"bottle_id": "match-id", "timestamp": "2025-01-01 00:00:20",
                 "status": "id-match"},
                {"bottle_id": "other-id", "timestamp": "2025-01-01 00:00:10",
                 "status": "timestamp-match"},
            ]).to_csv(bottles_path, index=False)

            evaluate(ground_truth_path, bottles_path, output_path, time_tolerance=1)
            result = pd.read_excel(output_path)

            self.assertEqual(result.loc[0, "status_prediction"], "id-match")


if __name__ == "__main__":
    unittest.main()
