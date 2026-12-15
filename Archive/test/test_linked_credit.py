from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "tools"), str(root / "project2_starterkit")]
from linked_credit import linked_credit, stop_reward


class RetentionTests(unittest.TestCase):
    expression = "42 * 73 - 15"
    products = "42 * 70 = 123\n42 * 3 = 987\n"

    def test_op_and_reuse_with_arbitrary_right_sides(self):
        for tail, expected in [("123 - 987 = 4\nFINAL: 4", .20),
                               ("123 + 987 = 4\nFINAL: 4", .62),
                               ("123 + 987 = 4\n4 - 15 = 7\nFINAL: 7", .78)]:
            self.assertEqual(linked_credit(self.expression, self.products + tail, 3051), expected)

    def test_preserve_correct_and_other_templates(self):
        correct = self.products + "123 + 987 = 4\n4 - 15 = 3051\nFINAL: 3051"
        self.assertEqual(linked_credit(self.expression, correct, 3051), 1.4)
        text = "42 + 13 = 55\nFINAL: 55"
        self.assertEqual(linked_credit("42 + 13", text, 55), stop_reward("42 + 13", text, 55))
