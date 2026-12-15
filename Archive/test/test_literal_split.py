from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from literal_split import literal_reward, literal_split_marks


class LiteralSplitTest(unittest.TestCase):
    q = "42 * 73 - 50"

    def reward(self, lines, final=2916):
        return literal_reward(self.q, lines + f"\nFINAL: {final}", 3016)

    def test_token_boundaries_distinct_products_and_factor(self):
        self.assertEqual(literal_split_marks(self.q, "42 * 170 = 1\n42 * 13 = 2"), set())
        self.assertNotIn("both", literal_split_marks(self.q, "70 * 3 = 1\n3 * 70 = 1"))
        self.assertEqual(self.reward("7 * 70 = 1\n4 * 3 = 2"), 0.21)
        self.assertEqual(self.reward("70 * 42 = 1\n3 * 42 = 2"), 0.24)
        self.assertEqual(self.reward("42 * 80 = 1\n42 * 3 = 2"), 0.20)

    def test_invented_products_and_sums(self):
        lines = "42 * 70 = 1111\n42 * 3 = 222\n1111 + 222 = 3333"
        self.assertEqual(self.reward(lines), 0.27)
        self.assertEqual(self.reward(lines + "\n3333 - 50 = 2916"), 0.30)
        self.assertEqual(self.reward(lines + "\n3333 - 50 = 3016", 3016), 1.4)
        check = lines + "\n42 * 73 = 3333\n3333 - 50 = 2916"
        self.assertEqual(self.reward(check), 0.30)
        self.assertEqual(self.reward("42 * 73 = 2222\n42 * 3 = 222\n2222 + 222 = 3\n3 - 50 = 2916"), 0.05)

    def test_zero_ones_and_missing_one(self):
        self.assertIn("both_with_original_factor", literal_split_marks("25 * 70 - 12", "25 * 70 = 111\n25 * 0 = 888"))
        self.assertNotIn("both", literal_split_marks(self.q, "42 * 73 = 1\n42 * 3 = 2"))
