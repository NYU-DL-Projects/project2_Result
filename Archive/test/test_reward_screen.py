from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "tools"), str(root / "project2_starterkit")]
from reward_screen import compare_group


class RewardScreenTests(unittest.TestCase):
    def setUp(self):
        self.texts = ["FINAL: 12"] * 4 + ["FINAL: 13"] * 4
        self.base = lambda q, text, gold, work: float(text == "FINAL: 12")

    def compare(self, candidate):
        return compare_group("4 * 3", self.texts, 12, self.base, candidate)

    def test_constant_shift_has_no_learning_signal(self):
        screen = self.compare(lambda *args: 1 + self.base(*args))
        self.assertEqual(screen["changed_draws"], 8)
        self.assertEqual(screen["changed_pairs"], 0)
        self.assertFalse(screen["meaningful"])

    def test_preference_changes_within_a_tie(self):
        self.texts[-1] = "4 * 3 = 13\nFINAL: 13"
        screen = self.compare(lambda q, text, gold, work: self.base(q, text, gold, work)
                              + 0.3 * ("=" in text))
        self.assertEqual(screen["changed_pairs"], 3)
        self.assertEqual(screen["exact_priority_violations"], 0)
        self.assertTrue(screen["meaningful"])

    def test_wrong_final_beating_correct_is_detected(self):
        screen = self.compare(lambda q, text, gold, work: 1 - self.base(q, text, gold, work))
        self.assertEqual(screen["exact_priority_violations"], 16)
