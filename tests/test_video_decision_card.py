import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.scripts.modular_pipeline.video_parser.video_parser import (
    decision_card_content,
    draw_bottle_table,
    draw_decision_card,
    schedule_decision_cards,
)


class DecisionCardTests(unittest.TestCase):
    def test_card_colors_complete_valid_decision_green(self):
        prediction = {
            "station_action": "FILL",
            "visual_status": "OK",
            "tare_kg": 10.7,
            "tare_status": "accepted",
            "approval_until_year": 2025,
            "approval_status": "accepted",
            "approval_valid": True,
        }

        content = decision_card_content(prediction)

        self.assertEqual([text for text, _ in content],
                         ["FILL", "Visual: OK", "Tare: 10.7 kg", "Year: 2025"])
        self.assertTrue(all(color == (60, 220, 70) for _, color in content))

    def test_expired_year_stays_visible_but_red_and_missing_fields_are_question_marks(self):
        expired = {
            "station_action": "PUSH",
            "visual_status": "OK",
            "tare_kg": 10.7,
            "tare_status": "accepted",
            "approval_until_year": 2024,
            "approval_status": "accepted",
            "approval_valid": False,
        }
        content = decision_card_content(expired)
        self.assertEqual(content[3], ("Year: 2024", (70, 70, 255)))

        incomplete = decision_card_content({
            "final_status": "INCOMPLETE",
            "status": "NOT_CHECKED",
            "ocr_fields": {},
        })
        self.assertEqual([text for text, _ in incomplete],
                         ["INCOMPLETE", "Visual: ?", "Tare: ?", "Year: ?"])
        self.assertEqual(incomplete[0][1], (160, 160, 160))
        self.assertTrue(all(color == (70, 70, 255) for _, color in incomplete[1:]))

    def test_new_card_overwrites_an_active_card_and_each_waits_for_ready_frame(self):
        first = {"bottle_id": 1, "ready_frame": 10}
        second = {"bottle_id": 2, "ready_frame": 15}

        cards = schedule_decision_cards({1: first, 2: second}, fps=10, start=0, end=100)

        self.assertEqual([(start, stop, prediction["bottle_id"]) for start, stop, prediction in cards],
                         [(10, 25, 1), (15, 30, 2)])
        active = cards[0]
        for card in cards[1:]:
            if card[0] <= 15:
                active = card
        self.assertEqual(active[2]["bottle_id"], 2)

    def test_cards_skip_pre_clip_results_and_clip_at_render_end(self):
        predictions = {
            1: {"bottle_id": 1, "ready_frame": 5},
            2: {"bottle_id": 2, "ready_frame": 95},
        }

        cards = schedule_decision_cards(predictions, fps=10, start=10, end=100)

        self.assertEqual([(start, stop, prediction["bottle_id"]) for start, stop, prediction in cards],
                         [(95, 100, 2)])

    def test_card_and_table_fit_in_panel_without_overlap(self):
        panel = np.zeros((360, 640, 3), dtype=np.uint8)
        prediction = {"bottle_id": 1, "station_action": "PUSH", "visual_status": "OK",
                      "tare_kg": 10.7, "tare_status": "accepted", "approval_until_year": 2024,
                      "approval_status": "accepted", "approval_valid": False, "ready_frame": 1,
                      "decision_messages": ["Certification expired. OCR read 2024."]}
        with patch("src.scripts.modular_pipeline.video_parser.video_parser.cv2.putText") as put_text, \
             patch("src.scripts.modular_pipeline.video_parser.video_parser.cv2.rectangle") as rectangle:
            bottom = draw_decision_card(panel, prediction, top=100)
            draw_bottle_table(panel, {1: prediction}, synchronized_frame=2, start=0,
                              table_top=bottom + 24)

        self.assertEqual(rectangle.call_args_list[0].args[1:4],
                         ((10, 100), (630, bottom), (16, 16, 16)))
        calls = put_text.call_args_list
        labels = [call.args[1] for call in calls]
        self.assertIn("Latest bottle 1 | PUSH", labels)
        self.assertIn("Visual: OK", labels)
        self.assertIn("Tare: 10.7 kg", labels)
        self.assertIn("Year: 2024", labels)
        self.assertIn("Certification expired. OCR read 2024.", labels)
        self.assertNotIn("OCR", labels)
        self.assertIn("YEAR", labels)
        heading = next(call for call in calls if call.args[1] == "BOTTLE INSPECTIONS (newest first)")
        self.assertGreater(heading.args[2][1] - cv2.getTextSize(
            heading.args[1], heading.args[3], heading.args[4], heading.args[6])[0][1], bottom)
        for call in calls:
            (_, text, (x, y), font, scale, _, thickness, *_) = call.args
            (width, height), descent = cv2.getTextSize(text, font, scale, thickness)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y - height, 0)
            self.assertLess(x + width, panel.shape[1])
            self.assertLess(y + descent, panel.shape[0])

    def test_long_messages_leave_room_for_table(self):
        panel = np.zeros((360, 640, 3), dtype=np.uint8)
        prediction = {"bottle_id": 1, "final_status": "INCOMPLETE", "status": "NOT_CHECKED",
                      "ready_frame": 1, "decision_messages": ["A very long warning " * 60]}
        with patch("src.scripts.modular_pipeline.video_parser.video_parser.cv2.putText") as text:
            bottom = draw_decision_card(panel, prediction, top=100)
            draw_bottle_table(panel, {1: prediction}, 1, 0, bottom + 24)
        labels = [call.args[1] for call in text.call_args_list]
        self.assertTrue(any(label.endswith("...") for label in labels))
        self.assertIn("BOTTLE INSPECTIONS (newest first)", labels)
        self.assertIn("1", labels)


if __name__ == "__main__":
    unittest.main()
