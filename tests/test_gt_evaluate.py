import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from src.scripts.modular_pipeline.gt_evaluator import evaluate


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

            self.assertEqual(worksheet.auto_filter.ref, "A1:H3")
            self.assertEqual(len(worksheet.conditional_formatting), 0)
            self.assertEqual(worksheet["A1"].fill.fgColor.rgb, "004472C4")
            self.assertEqual(worksheet["D1"].fill.fgColor.rgb, "00548235")
            self.assertEqual(worksheet["A2"].fill.fgColor.rgb, "FFDDEBF7")
            self.assertEqual(worksheet["D2"].fill.fgColor.rgb, "FFE2F0D9")
            workbook.close()

    def test_sequence_match_takes_precedence_over_timestamp_after_id_misses(self):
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
            result = pd.read_excel(output_path, sheet_name="Results")

            self.assertEqual(result.loc[0, "status_prediction"], "wrong-time")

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
            result = pd.read_excel(output_path, sheet_name="Results")

            self.assertEqual(result.loc[0, "status_prediction"], "id-match")

    def test_worker_push_and_pipeline_fill_highlights_the_whole_row_red(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ground_truth_path = root / "ground_truth.xlsx"
            bottles_path = root / "bottles.csv"
            output_path = root / "results.xlsx"

            pd.DataFrame([
                {"id": 1, "Primagaz_status": "NOK"},
                {"id": 2, "Primagaz_status": "OK"},
            ]).to_excel(ground_truth_path, index=False)
            pd.DataFrame([
                {"bottle_id": 1, "station_action": "FILL",
                 "matching_status": "matched", "crossing_in_clip": True},
                {"bottle_id": 2, "station_action": "FILL",
                 "matching_status": "matched", "crossing_in_clip": True},
            ]).to_csv(bottles_path, index=False)

            evaluate(ground_truth_path, bottles_path, output_path)
            workbook = load_workbook(output_path)
            worksheet = workbook["Results"]
            for cell in worksheet[2]:
                self.assertEqual(cell.fill.fill_type, "solid")
                self.assertEqual(cell.fill.fgColor.rgb, "FFFFC7CE")
            for cell in worksheet[3]:
                self.assertNotEqual(cell.fill.fgColor.rgb, "FFFFC7CE")
            workbook.close()


if __name__ == "__main__":
    unittest.main()
