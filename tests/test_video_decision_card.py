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
                         [(10, 100, 1), (15, 100, 2)])
        active = cards[0]
        for card in cards[1:]:
            if card[0] <= 15:
                active = card
        self.assertEqual(active[2]["bottle_id"], 2)

    def test_renderer_draws_opaque_card_and_table_has_no_ocr_column(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        prediction = {"final_status": "OK", "visual_status": "OK", "tare_status": "missing",
                      "approval_status": "missing"}
        with patch("src.scripts.modular_pipeline.video_parser.video_parser.cv2.putText") as put_text, \
             patch("src.scripts.modular_pipeline.video_parser.video_parser.cv2.rectangle") as rectangle:
            draw_decision_card(frame, prediction)
            draw_bottle_table(np.zeros((500, 640, 3), dtype=np.uint8), {1: {
                **prediction, "bottle_id": 1, "ready_frame": 1,
            }}, synchronized_frame=2, start=0)

        self.assertEqual(rectangle.call_args_list[0].args[1:4],
                         ((490, 255), (790, 465), (16, 16, 16)))
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertNotIn("OCR", labels)
        self.assertIn("YEAR", labels)
        card_lines = [call for call in put_text.call_args_list if call.args[1].startswith(
            ("Visual:", "Tare:", "Year:"))]
        self.assertEqual([call.args[2][1] for call in card_lines], [353, 391, 429])
        self.assertTrue(all(call.args[4] == 0.75 and call.args[6] == 2 for call in card_lines))
        for call in card_lines:
            text_width = cv2.getTextSize(call.args[1], cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0]
            self.assertEqual(call.args[2][0], 490 + (300 - text_width) // 2)


if __name__ == "__main__":
    unittest.main()
