import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from src.scripts.modular_pipeline import gt_evaluator


class WorkshopMetricsTests(unittest.TestCase):
    def open_export(self, folder, reference, predictions):
        ground_truth, bottles = folder / "reference.xlsx", folder / "bottles.csv"
        reference.to_excel(ground_truth, index=False)
        predictions.to_csv(bottles, index=False)
        output = gt_evaluator.main(["--ground-truth", str(ground_truth), "--bottles",
                                   str(bottles), "--output", str(folder / "results.xlsx")])
        return load_workbook(output, data_only=True)

    def export(self, reference, predictions):
        with tempfile.TemporaryDirectory() as directory:
            workbook = self.open_export(Path(directory), reference, predictions)
            try:
                self.assertEqual(workbook.sheetnames[:2], ["Metrics", "Results"])
                sheet = workbook["Metrics"]
                metrics = iter(sheet.values)
                self.assertEqual(next(metrics), ("Metric", "Value", "Basis"))
                scores = {name: value for name, value, _ in metrics}
                self.assertEqual(
                    list(scores),
                    ["Observed dangerous fills (%)", "PUSH F3", "Tare RMSE (g)",
                     "Bottles predicted FILL", "Bottles predicted PUSH",
                     "Bottles predicted INCOMPLETE", "Primagaz pushes caught",
                     "Lecturer pushes caught", "Tares correctly identified",
                     "Approval years correctly identified"],
                )
                self.assertEqual(sheet["A2"].value, "Observed dangerous fills (%)")
                if isinstance(sheet["B2"].value, (int, float)):
                    self.assertIn("%", sheet["B2"].number_format)
                results = iter(workbook["Results"].values)
                headers = next(results)
                return scores, [dict(zip(headers, row)) for row in results]
            finally:
                workbook.close()

    def test_matching_and_course_scores(self):
        reference = pd.DataFrame([
            ("A", 10, None, "NOK", "7,53"),
            (None, 20, None, "OK", "10.60"),
            (None, None, None, None, None),
            (None, None, None, None, 13.8),  # Lecturer note without a passage
            (None, 30, "2026-01-01 13:00:00", "NOK", "12.0?"),
            (None, 40, None, "OK", None),
            (None, 50, None, "OK", 12.6),
            (None, 60, None, "NOK", 13.2),
        ], columns=["Sequence", "id", "Time", "Primagaz_status", "tarra"])
        predictions = pd.DataFrame([
            ("A", 999, None, "FILL", 8.03),
            (None, 20, None, "PUSH", 11.6),
            (None, 333, "2026-01-01 13:00:01", "PUSH", 12.3),
            (None, 40, None, "PUSH", 10.5),
            (None, 50, None, "FILL", 12.0),
            (None, 888, None, "FILL", 25.0),
        ], columns=["sequence", "bottle_id", "timestamp", "station_action", "tare_kg"])

        scores, rows = self.export(reference, predictions)
        self.assertEqual([row["match_method"] for row in rows], [
            "sequence", "bottle_id", None, None, "timestamp", "bottle_id", "bottle_id",
            "unmatched_reference", "unmatched_prediction"])
        self.assertEqual([row["tare_error_g"] for row in rows],
                         [500, 1000, None, None, None, None, -600, None, None])
        self.assertEqual([row["dangerous_fill"] for row in rows],
                         [True, False, None, None, False, False, False, None, None])
        self.assertAlmostEqual(scores["Observed dangerous fills (%)"], 1 / 6)
        self.assertAlmostEqual(scores["PUSH F3"], 10 / (10 + 9 + 2))
        self.assertAlmostEqual(scores["Tare RMSE (g)"], math.sqrt((500**2 + 1000**2 + 600**2) / 3))

    def test_summary_action_counts_and_operator_push_catch_ratio(self):
        reference = pd.DataFrame([
            (1, "NOK", "NOK"), (2, "NOK", "NOK"),
            (3, "OK", "OK"), (4, "NOK", "OK"),
        ], columns=["id", "Primagaz_status", "classification"])
        predictions = pd.DataFrame([
            (1, "PUSH", "NOK"),
            (2, "FILL", "INCOMPLETE"),
            (3, "PUSH", "INCOMPLETE"),
            (4, "PUSH", "INCOMPLETE"),
        ], columns=["bottle_id", "station_action", "status"])
        predictions["matching_status"] = "matched"
        predictions["crossing_in_clip"] = True

        scores, _ = self.export(reference, predictions)

        self.assertEqual(scores["Bottles predicted FILL"], 1)
        self.assertEqual(scores["Bottles predicted PUSH"], 3)
        self.assertEqual(scores["Bottles predicted INCOMPLETE"], 3)
        self.assertEqual(scores["Primagaz pushes caught"], "2 / 3")
        self.assertEqual(scores["Lecturer pushes caught"], "1 / 2")

    def test_tare_and_approval_year_accuracy_use_available_normalized_pairs(self):
        reference = pd.DataFrame([
            (1, 10.6, 2036),
            (2, 15.0, 2026),
            (3, 15.6, None),
            (4, "?", 2029),
            (5, 10.8, 2032),
        ], columns=["id", "tarra", "year"])
        predictions = pd.DataFrame([
            (1, 10.68, "accepted", 2036.0, "accepted"),
            (2, 15.09, "accepted", 2027, "accepted"),
            (3, 15.68, "accepted", 2029, "accepted"),
            (4, 17.0, "accepted", 2029, "accepted"),
            (5, 10.7, "accepted", 2032, "accepted"),
        ], columns=["bottle_id", "tare_kg", "tare_status",
                    "approval_until_year", "approval_status"])
        predictions["matching_status"] = "matched"
        predictions["crossing_in_clip"] = True

        scores, _ = self.export(reference, predictions)

        self.assertEqual(scores["Tares correctly identified"], "3 / 4")
        self.assertEqual(scores["Approval years correctly identified"], "3 / 4")

    def test_absent_or_invalid_action_does_not_inherit_visual_status(self):
        reference = pd.DataFrame([{"id": 1, "tarra": 10, "Primagaz_status": "NOK"}])
        for action in ({}, {"station_action": None}, {"station_action": "UNKNOWN"}):
            with self.subTest(action=action):
                predictions = pd.DataFrame([{"bottle_id": 1, "status": "OK", "tare_kg": 11, **action}])
                scores, (row,) = self.export(reference, predictions)
                self.assertIsNone(row["dangerous_fill"])
                self.assertEqual(scores["Observed dangerous fills (%)"], "N/A")
                self.assertEqual(scores["PUSH F3"], "N/A")
                self.assertEqual(scores["Tare RMSE (g)"], 1000)
                self.assertEqual(scores["Lecturer pushes caught"], "0 / 0")
                self.assertEqual(scores["Tares correctly identified"], "0 / 1")
                self.assertEqual(scores["Approval years correctly identified"], "0 / 0")

    def test_unreadable_lecturer_tare_and_empty_predictions(self):
        reference = pd.DataFrame([{"id": 1, "tarra": "10.0?", "Pr_Tare_KG": 9.0,
                                   "Primagaz_status": "OK"}])
        predictions = pd.DataFrame([{"bottle_id": 1, "station_action": "FILL", "tare_kg": 11}])
        for bottles in (predictions, predictions.iloc[:0]):
            with self.subTest(predictions=len(bottles)):
                scores, (row,) = self.export(reference, bottles)
                self.assertIsNone(row["tare_error_g"])
                self.assertIsNone(row["dangerous_fill"])
                self.assertEqual(scores["Observed dangerous fills (%)"], "N/A")
                self.assertEqual(scores["PUSH F3"], "N/A")
                self.assertEqual(scores["Tare RMSE (g)"], "N/A")

    def test_all_push_can_score_zero_without_any_tare_readings(self):
        reference = pd.DataFrame([{"id": 1, "Primagaz_status": "OK"}])
        predictions = pd.DataFrame([{"bottle_id": 1, "station_action": "PUSH"}])
        scores, (row,) = self.export(reference, predictions)
        self.assertEqual(row["dangerous_fill"], False)
        self.assertEqual(scores["Observed dangerous fills (%)"], 0)
        self.assertEqual(scores["PUSH F3"], 0)
        self.assertEqual(scores["Tare RMSE (g)"], "N/A")

    def test_only_matched_camera_passages_in_the_clip_contribute_results(self):
        reference = pd.DataFrame([
            (9, "OK"), (23, "NOK"), (32, "NOK"), (42, "OK"),
            (54, "OK"), (82, "NOK"), (93, "OK"),
        ], columns=["id", "Primagaz_status"])
        reference["tarra"] = 10
        predictions = pd.DataFrame([
            (9,  "matched",        False, True,  "FILL", 30),
            (23, "matched",        True,  False, "PUSH", None),
            (32, "ambiguous",      True,  False, "FILL", 30),
            (42, "missing_camera", True,  False, "PUSH", 30),
            (54, "matched",        True,  False, "PUSH", 10.1),
            (93, "matched",        True,  True,  "FILL", 10.5),
        ], columns=["bottle_id", "matching_status", "crossing_in_clip", "inspection_complete",
                    "station_action", "tare_kg"])

        scores, rows = self.export(reference, predictions)
        self.assertEqual([row["station_action_prediction"] for row in rows],
                         ["FILL", "PUSH", "FILL", "PUSH", "PUSH", None, "FILL"])
        self.assertEqual([row["dangerous_fill"] for row in rows],
                         [None, False, None, None, False, None, True])
        self.assertEqual([row["tare_error_g"] for row in rows],
                         [None, None, None, None, 100, None, 500])
        self.assertAlmostEqual(scores["Observed dangerous fills (%)"], 1 / 7)
        self.assertAlmostEqual(scores["PUSH F3"], 10 / 11)
        self.assertAlmostEqual(scores["Tare RMSE (g)"], math.sqrt((100**2 + 500**2) / 2))

    def test_a_run_of_only_unfinished_passages_has_no_scores(self):
        reference = pd.DataFrame([
            {"id": 81, "Primagaz_status": "NOK", "tarra": 10},
            {"id": 94, "Primagaz_status": "OK", "tarra": 10},
        ])
        predictions = pd.DataFrame([
            (81, "missing_camera", True, "PUSH", 10),
            (94, "matched", False, "FILL", 12),
        ], columns=["bottle_id", "matching_status", "crossing_in_clip", "station_action", "tare_kg"])

        scores, rows = self.export(reference, predictions)
        for key in ("PUSH F3", "Tare RMSE (g)", "Observed dangerous fills (%)"):
            self.assertEqual(scores[key], "N/A")
        self.assertTrue(all(row["dangerous_fill"] is None and row["tare_error_g"] is None
                            for row in rows))

    def test_recorded_push_survives_unusable_images_or_an_unaccepted_tare(self):
        reference = pd.DataFrame([
            (5, "NOK", 10), (8, "OK", 10), (12, "OK", 10), (17, "OK", 10),
        ], columns=["id", "Primagaz_status", "tarra"])
        predictions = pd.DataFrame([
            (5,  "INCOMPLETE", "missing",        None, "PUSH"),
            (8,  "OK",         "low_confidence", 12,   "PUSH"),
            (12, "OK",         "ambiguous",      11,   "FILL"),
            (17, "OK",         "accepted",       10.2, "FILL"),
        ], columns=["bottle_id", "visual_status", "tare_status", "tare_kg", "station_action"])
        predictions["crossing_in_clip"] = True
        predictions["matching_status"] = "matched"
        predictions["inspection_complete"] = [False, False, False, True]
        predictions["error"] = ["Could not read three usable crops.", None, None, None]

        scores, rows = self.export(reference, predictions)
        self.assertEqual([row["tare_error_g"] for row in rows], [None, None, None, 200])
        self.assertIsNone(rows[2]["dangerous_fill"])
        self.assertEqual(scores["Tare RMSE (g)"], 200)
        self.assertAlmostEqual(scores["PUSH F3"], 10 / 11)

    def test_rmse_truncates_each_tare_to_tenths_and_safety_uses_full_precision(self):
        reference = pd.DataFrame([
            (1, 10.6), (2, 10.59), (3, 9.69), (4, "10.6?"), (5, 10), (6, None),
        ], columns=["id", "tarra"])
        predictions = pd.DataFrame([
            (1, 10.68, "accepted"), (2, 10.6, "accepted"), (3, 10.11, "accepted"),
            (4, 10.6, "accepted"), (5, 11, "ambiguous"), (6, 10, "accepted"),
        ], columns=["bottle_id", "tare_kg", "tare_status"])
        predictions["station_action"] = "FILL"

        scores, rows = self.export(reference, predictions)
        self.assertAlmostEqual(scores["Tare RMSE (g)"], math.sqrt((0**2 + 100**2 + 500**2) / 3))
        self.assertEqual([row["tare_error_g"] for row in rows], [80, 10, 420, None, None, None])
        self.assertEqual([row["dangerous_fill"] for row in rows],
                         [False, False, False, None, None, None])

    def test_results_store_tare_kg_to_tenths_and_keep_source_precision_for_safety(self):
        reference = pd.DataFrame([
            ("A.01", 1, "9,69", 9.98, 9980), ("A.02", 2, "10.68?", None, None),
        ], columns=["Sequence", "id", "tarra", "Pr_Tare_KG", "Pr_tare_gram"])
        predictions = pd.DataFrame([
            (1, 10.11, "FILL", 0.1234), (2, None, "PUSH", 0.2789),
        ], columns=["bottle_id", "tare_kg", "station_action", "inspection_seconds"])

        with tempfile.TemporaryDirectory() as directory:
            workbook = self.open_export(Path(directory), reference, predictions)
            self.addCleanup(workbook.close)
            cells = iter(workbook["Results"].rows)
            headers = [cell.value for cell in next(cells)]
            first, second = (dict(zip(headers, row)) for row in cells)
            for name, expected in [("tarra", 9.6), ("Pr_Tare_KG", 9.9), ("tare_kg_prediction", 10.1)]:
                with self.subTest(column=name):
                    self.assertEqual(first[name].data_type, "n")
                    self.assertEqual(first[name].value, expected)
                    self.assertEqual(first[name].number_format, "0.0")
            self.assertEqual(first["tare_error_g"].value, 420)
            self.assertIs(first["dangerous_fill"].value, False)
            self.assertEqual(first["inspection_seconds_prediction"].value, 0.1234)
            self.assertEqual(first["Pr_tare_gram"].value, 9980)
            self.assertEqual(first["Sequence"].value, "A.01")
            self.assertEqual(second["tarra"].value, "10.6?")
            self.assertIsNone(second["tare_kg_prediction"].value)
            self.assertIsNone(second["Pr_Tare_KG"].value)
            self.assertIsNone(second["tare_error_g"].value)

    def test_old_verified_tares_are_omitted_from_export(self):
        reference = pd.DataFrame([{"id": 3, "tarra": 10.6, "verified_tare_kg": 13}])
        predictions = pd.DataFrame([{"bottle_id": 3, "tare_kg": 10.68, "verified_tare_kg": 10}])

        scores, (row,) = self.export(reference, predictions)
        self.assertNotIn("verified_tare_kg", row)
        self.assertNotIn("verified_tare_kg_prediction", row)
        self.assertEqual(scores["Tare RMSE (g)"], 0)
        for retired in ("Stamp RMSE (g)", "Stamp RMSE on shared pairs (g)",
                        "Lecturer RMSE on shared pairs (g)"):
            self.assertNotIn(retired, scores)
