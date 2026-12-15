from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from frozen_t56_products import coverage_at_sizes, products_in_work, training_questions


class FrozenProductCheck(unittest.TestCase):
    def test_factor_pairs_accept_either_orientation_and_ignore_working_values(self):
        expr = "23 * 64 - 13"
        for text in ("23 * 6 = 1\n4 * 23 = 2", "23 × 60 = 0\n23 × 4 = 0",
                     "20 * 64 + 3 * 64", r"23 \times 4 + 23 \times 60"):
            self.assertTrue(products_in_work(expr, text), text)
        for text in ("23 * 64 = 1450\n1450 - 13 = 1437", "123 * 6 + 23 * 4",
                     "23 * 4\nFINAL: 23 * 60"):
            self.assertFalse(products_in_work(expr, text), text)

    def test_nested_coverage_requires_both_conditions_on_the_same_draw(self):
        expression = "23 * 64 - 13"
        labels = {expression: 77}
        draws = [dict(expression=expression, draw=i, finished=True, completion="FINAL: 0") for i in range(32)]
        draws[0]["completion"] = "FINAL: 77"
        draws[8]["completion"] = "23 * 60 + 23 * 4\nFINAL: 0"
        draws[17]["completion"] = "23 * 6 + 23 * 4\nFINAL: 77"
        metrics = coverage_at_sizes(draws, labels, (8, 16, 32))
        self.assertEqual([metrics[size]["both_expressions"] for size in ("8", "16", "32")], [0, 1, 1])
        self.assertEqual([metrics[size]["qualifying_expressions"] for size in ("8", "16", "32")],
                         [[], [], [expression]])
        with self.assertRaises(ValueError):
            coverage_at_sizes(draws[:-1], labels, (32,))

    def test_equal_digits_require_two_written_occurrences(self):
        self.assertFalse(products_in_work("23 * 44 - 17", "23 * 4 = 92"))
        self.assertTrue(products_in_work("23 * 44 - 17", "23 * 4 = 92\n4 * 23 = 93"))

    def test_renaming_and_reordering_ids_does_not_change_input_order_or_labels(self):
        rows = [{"expression":f"{a} * {b} - 11", "answer":"10", "id":f"x{a}{b}"}
                for a in range(10,20) for b in range(20,45)]
        original = training_questions(rows, {r["id"] for r in rows})
        for i,row in enumerate(reversed(rows)):
            row["id"] = f"replacement{i}"
        self.assertEqual(original, training_questions(reversed(rows), {r["id"] for r in rows}))

if __name__ == "__main__":
    unittest.main()
