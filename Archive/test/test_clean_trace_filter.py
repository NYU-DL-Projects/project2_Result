"""Verify final-answer-only + structural trace filtering (zero Python intermediate arithmetic)."""

import ast
import csv
import inspect
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]  # The kit holds the starter parser.

import clean_trace_filter as ctf


class CleanTraceFilterTests(unittest.TestCase):
    def test_module_contains_no_intermediate_arithmetic_operators(self):
        """Guard the compliance rule: clean_trace_filter.py must not evaluate *, +, - on numeric values."""
        source = inspect.getsource(ctf)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Sub, ast.FloorDiv, ast.Mod)):
                self.fail(f"Disallowed arithmetic BinOp {type(node.op).__name__} at line {node.lineno}")

    def test_final_answer_only_accepts_format_and_rejects_wrong_final(self):
        row = {"expression": "52 * 59 - 93", "answer": "2975"}
        good_4 = "52 * 50 = 2600\n52 * 9 = 468\n2600 + 468 = 3068\n3068 - 93 = 2975\nFINAL: 2975"
        good_5_tens = "52 * 50 = 2600\n52 * 9 = 468\n2600 + 468 = 3068\n3068 - 90 = 2978\n2978 - 3 = 2975\nFINAL: 2975"
        good_5_ones = "52 * 50 = 2600\n52 * 9 = 468\n2600 + 468 = 3068\n3068 - 3 = 3065\n3065 - 90 = 2975\nFINAL: 2975"
        self.assertTrue(ctf.format_only_partial_products(row, good_4))
        self.assertTrue(ctf.format_only_split_subtraction(row, good_5_tens, order="tens_first"))
        self.assertFalse(ctf.format_only_split_subtraction(row, good_5_tens, order="ones_first"))
        self.assertTrue(ctf.format_only_split_subtraction(row, good_5_ones, order="ones_first"))
        self.assertTrue(ctf.format_only_working(row, good_5_tens, allow_split_subtraction=True))
        # Wrong final answer is always rejected.
        self.assertFalse(ctf.format_only_partial_products(row, good_4.replace("2975", "3075")))
        self.assertFalse(ctf.format_only_split_subtraction(row, good_5_tens.replace("2975", "3075"), order="tens_first"))
        # Broken operand wiring is rejected.
        self.assertFalse(ctf.format_only_split_subtraction(row, good_5_tens.replace("2978 - 3", "2979 - 3"), order="tens_first"))
        # Zero intermediate oracle: self-canceling intermediate with correct structure + FINAL is NOT rejected by Python arithmetic.
        self_canceling = "52 * 50 = 2700\n52 * 9 = 468\n2700 + 468 = 3168\n3168 - 93 = 2975\nFINAL: 2975"
        self.assertTrue(ctf.format_only_partial_products(row, self_canceling))

    def test_skeleton_uses_only_surface_digits_and_no_answer(self):
        prompt = ctf.split_subtraction_skeleton("52 * 59 - 93", mode="tens_first")
        self.assertIn("52 * 50 = ___", prompt)
        self.assertIn("52 * 9 = ___", prompt)
        self.assertIn("___ - 90 = ___", prompt)
        self.assertIn("___ - 3 = ___", prompt)
        self.assertNotIn("2975", prompt)
        self.assertNotIn("2600", prompt)
        # Zero ones digit stays 5 lines (no "- 0").
        p_zero = ctf.split_subtraction_skeleton("22 * 92 - 40", mode="tens_first")
        self.assertIn("___ - 40 = ___", p_zero)
        self.assertNotIn("___ - 0 = ___", p_zero)

    def test_nineteen_high_error_ids_are_all_train_hard_questions(self):
        with (KIT / "train.csv").open(newline="") as stream:
            rows = {r["id"]: r for r in csv.DictReader(stream)}
        self.assertEqual(len(ctf.T45_HIGH_ERROR_TRAIN_IDS), 19)
        for tid in ctf.T45_HIGH_ERROR_TRAIN_IDS:
            self.assertIn(tid, rows)
            self.assertTrue(ctf.HARD.fullmatch(rows[tid]["expression"]))


if __name__ == "__main__":
    unittest.main()
