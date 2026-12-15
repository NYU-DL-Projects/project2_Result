from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from fresh_hierarchy import TEMPLATES, balanced, messages, scalar_reward, training_reward_probe, written_split


class FreshHierarchyTests(unittest.TestCase):
    def test_levels_and_override(self):
        expr = "18 * 24 - 7"
        cases = [
            ("425", 0), ("FINAL: 425\nFINAL: 415", 0),
            ("FINAL: 415", 0.1), ("18 * 24 - 7 = 415\nFINAL: 415", 0.2),
            ("24 - 7 = 17\n18 * 17 = 415\nFINAL: 415", 0.2),
            ("18 * 24 = 422\n422 - 7 = 415\nFINAL: 415", 0.3),
            ("18 * 24 = 422\n421 - 7 = 415\nFINAL: 415", 0.2),
            ("18 * 24 = 422\n422 - 8 = 415\nFINAL: 415", 0.2),
            ("18 * 24 - 7 = 422 - 7 = 415\nFINAL: 415", 0.3),
            ("18 * 24 - 7 = 422 - 7 = 415\nFINAL: 416", 0.2),
            ("FINAL: 425", 1), ("unstructured working\nFINAL: 425", 1),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(scalar_reward(expr,text,425), expected)
        self.assertEqual(scalar_reward(expr,cases[5][0],425,"reference"), 0.1)

    def test_partial_credit_accepts_input_operations_without_checking_their_values(self):
        expr = "18 * 24 - 7"
        for line in ("24 × 18 = -99", "18 * 24 - 7 = 0 - 7 = 42"):
            self.assertEqual(scalar_reward(expr, line, 425), 0.05)
            response = f"Here is my work.\n{line}\nFINAL: 413"
            self.assertEqual(scalar_reward(expr, response, 425), 0.15)
            self.assertEqual(scalar_reward(expr, response, 425, "original"), 0.1)
            self.assertEqual(scalar_reward(expr, response, 425, "reference"), 0.1)
            self.assertEqual(scalar_reward(expr, line, 425, "original"), 0)
            self.assertEqual(scalar_reward(expr, response.replace("413", "425"), 425), 1)
        for text in ("18 * 24", "18 * 24 =", "18 * 24 = 12 * 3", "18 * 24 = 3 ** 2 = 9",
                     "9 * 9 = 81", "FINAL: ?\n18 * 24 = 50", "18 * 24 = 50\nMore text"):
            self.assertEqual(scalar_reward(expr, text, 425), 0)
        self.assertEqual(scalar_reward("34 - 17", "17 - 34 = 40", 17), 0)
        self.assertEqual(scalar_reward(expr, "9 * 9 = 81\nMore text\nFINAL: 42", 425), 0.1)

    def test_precedence_and_parentheses(self):
        for expr,text,gold in [
            ("50 + 6 * 7", "7 * 6 = 40\n50 + 40 = 90\nFINAL: 90",92),
            ("50 + 6 * 7", "50 + 6 * 7 = 50 + 40 = 90\nFINAL: 90",92),
            ("(43 - 17) * 6", "(43 − 17) × 6 = 24 × 6 = 144\nFINAL: 144",156),
        ]:
            self.assertEqual(scalar_reward(expr,text,gold),0.3)
        self.assertEqual(scalar_reward("29 + 45","29 + 45 = 75\nFINAL: 75",74),0.2)

    def test_split_product_order_requires_no_generated_split_labels(self):
        expr = "18 * 24 - 7"
        for text in [
            "18 * 20 = 350\n18 * 4 = 72\n350 + 72 = 422\n422 - 7 = 415",
            "18 * 24 - 7 = (18 * 20 + 18 * 4) - 7 = (350 + 72) - 7 = 422 - 7 = 415",
            "4 × 18 = 72\n20 × 18 = 350\n72 + 350 = 422\n422 − 7 = 415",
            "18 * 4 + 18 * 20 = 422\n422 - 7 = 415",
            "(18 * 4 + 18 * 20) - 7 = 415",
            "24 * 10 + 24 * 8 = 422\n422 - 7 = 415",
            "18 * 3 = 350\n18 * 8 = 72\n350 + 72 = 422\n422 - 7 = 415",
            "18 * 12 + 18 * 12 = 422\n422 - 7 = 415",
            "18 * 20 = 350\n18 * 20 = 72\n350 + 72 = 422\n422 - 7 = 415",
            # Both the chosen parts and the claimed results may be arithmetically wrong.
            "18 * 30 = 350\n18 * 8 = 72\n350 + 72 = 422\n422 - 7 = 415",
        ]:
            with self.subTest(text=text):
                self.assertEqual(scalar_reward(expr,text+"\nFINAL: 415",425),0.4)
                self.assertEqual(scalar_reward(expr,text+"\nFINAL: 415",425,"reference"),0.1)
                self.assertEqual(scalar_reward(expr,text.replace("415","425")+"\nFINAL: 425",425),1.0)

    def test_unused_or_unlinked_products_do_not_earn_decomposition_credit(self):
        expr = "18 * 24 - 7"
        for text, expected in [
            ("18 * 12 = 211\n211 + 211 = 422\n422 - 7 = 415",0.2),
            ("18 * 20 = 350\n18 * 20 = 350\n18 * 24 = 422\n422 - 7 = 415",0.3),
            ("18 * 20 = 350\n24 * 4 = 72\n350 + 72 = 422\n422 - 7 = 415",0.2),
            ("18 * 20 = 350\n18 * 4 = 72\n350 + 71 = 422\n422 - 7 = 415",0.2),
            ("18 * 20 = 350\n18 * 4 = 72\n18 * 24 = 422\n422 - 7 = 415",0.3),
            ("18 * 20 + 18 * 4 = 420\n18 * 24 = 422\n422 - 7 = 415",0.3),
            ("18 * 20 + 18 * 4 = 422\n18 * 24 = 422\n422 - 7 = 415",0.3),
            ("18 * 20 + 18 * 4 = 422\n422 - 8 = 415",0.2),
            ("18 * 20 + 18 * 4 = 422\n422 - 7 = 414",0.2),
        ]:
            with self.subTest(text=text):
                self.assertEqual(scalar_reward(expr,text+"\nFINAL: 415",425),expected)

    def test_balanced_fresh_examples(self):
        pool={t:{str(i):{"id":t+str(i)} for i in range(105)} for t in TEMPLATES}
        self.assertEqual(len(balanced(pool)),600)
        self.assertEqual(balanced(pool),balanced(pool))
        pool[TEMPLATES[-1]]={}
        with self.assertRaises(ValueError):
            balanced(pool)
        msg=messages("18 * 24 - 7")
        self.assertEqual(len(msg),1)
        self.assertIn("chain of equal expressions",msg[0]["content"])

    def test_probe_counts_visible_strategy_without_computing_results(self):
        expr = "18 * 24 - 7"
        self.assertFalse(written_split(expr, "18 * 24 = 432\n432 - 7 = 425\nFINAL: 425"))
        self.assertTrue(written_split(expr, "18 × 20 + 18 × 4 = 422\n422 - 7 = 415\nFINAL: 415"))
        self.assertTrue(written_split(expr, "18 * 3 = 99\n8 * 18 = 11\n99 + 11 = 115"))
        self.assertFalse(written_split(expr, "18 * 24 = 432\n18 * 24 + 7 = 439\nFINAL: 439"))

    def test_frozen_probe_separates_actual_reward_from_full_credit_override(self):
        row = dict(id="train_example", expression="18 * 24 - 17", answer="415")
        work = "18 * 20 + 18 * 4 = 422\n422 - 17 = "
        samples = [work+"405\nFINAL: 405", work+"415\nFINAL: 415",
                   "18 * 24 = 422\n422 - 17 = 405\nFINAL: 405"] + ["FINAL: 405"]*5
        items = [(row, dict(id=row["id"], draw=i, text=t, finished=True))
                 for i, t in enumerate(samples)]
        with TemporaryDirectory() as folder, patch("fresh_hierarchy.draws", return_value=items):
            counts = training_reward_probe([row], None, Path(folder), {row["id"]})
        self.assertEqual(counts["all"], counts["SFT demonstration"])
        m = counts["all"]
        self.assertEqual((m["draws"], m["tiers"]["0.4"], m["linked_correct"]), (8, 1, 1))
        self.assertEqual((m["groups_04_changes_ranking"], m["ranks_wrong_beyond_reference"]), (1, 1))
        self.assertEqual((m["hierarchy_mixed"], m["reference_mixed"], m["newly_mixed"]), (1, 1, 0))
