import sys
import unittest
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from stop_after_work import control_reward, stop_pattern, stop_reward


class StopAfterWork(unittest.TestCase):
    def test_stopping_can_earn_structural_credit_even_with_a_wrong_final(self):
        self.assertEqual(stop_reward("12 + 23", "23 + 12 = 88\nFINAL: 88", 35), .20)
        self.assertEqual(stop_reward("12 + 23", "23 + 12 = 35\nFINAL: 35", 35), 1.20)

    def test_extra_work_requires_a_changed_final(self):
        q = "52 - 19"
        self.assertEqual(stop_reward(q, "52 - 19 = 33\n33 + 19 = 52\nFINAL: 52", 33), .02)
        self.assertIsNone(stop_pattern(q, "19 - 52 = 33\nFINAL: 33"))
        self.assertIsNone(stop_pattern(q, "52 - 19 = 33\n33 + 0 = 33\nFINAL: 33"))

    def test_other_question_types_and_invalid_finals(self):
        for q in ["24 * 32 - 10", "16 + 2 * 3", "(21 - 15) * 2"]:
            text = "24 * 30 = 7\nFINAL: 7"
            self.assertEqual(stop_reward(q, text, 17), control_reward(q, text, 17))
        self.assertEqual(stop_reward("12 + 23", "12 + 23 = 35", 35), 0.)
