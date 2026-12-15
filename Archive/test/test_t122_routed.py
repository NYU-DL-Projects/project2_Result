"""Check T122 (the last step chosen by the written product's hundreds digit) and T123 (the union of the T116-format
corpora), both assembled from saved clean corpora without sampling."""

import ast
import csv
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
RESULT = ARCHIVE.parent / "result"
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import fill_in
import fill_in_complement as fic
import fill_in_complement_merged as fm
import fill_in_partials as fp
import fill_in_routed as fr
from group_recipes import (CHANGES, FORMAT_TASKS, FRESH_FROM_SOURCE, PARENTS, REFERENCE_REWARD_TASKS,
                           SEED_PAIRED_TASKS, SOURCE_REQUIRED, SOURCES, WARM_STARTS, controls_for, recipe)
from group_workflow import format_tools, read_rows

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T61_CORPUS = RESULT / "configs" / T61 / "sft-examples.jsonl"

# Written product 3040: hundreds digit 0, so T61's single subtraction.
H0 = ({"expression": "32 * 95 - 53", "answer": "2987"},
      "32 * 90 = 2880\n32 * 5 = 160\n2880 + 160 = 3040\n3040 - 53 = 2987\nFINAL: 2987")
H0_THROUGH = "32 * 90 = 2880\n32 * 5 = 160\n2880 + 160 = 3040\n3040 - 100 = 2940\n100 - 53 = 47\n2940 + 47 = 2987\nFINAL: 2987"
# Written product 3990: T116's lines through the hundred.
OTHER = ({"expression": "42 * 95 - 35", "answer": "3955"},
         "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 100 = 3890\n100 - 35 = 65\n3890 + 65 = 3955\nFINAL: 3955")
OTHER_DIRECT = "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 35 = 3955\nFINAL: 3955"
# Second factor ends in 0: one-line product, then the tail by the hundreds digit.
ONE_LINE_H0 = ({"expression": "26 * 40 - 53", "answer": "987"}, "26 * 40 = 1040\n1040 - 53 = 987\nFINAL: 987")
ONE_LINE_OTHER = ({"expression": "31 * 60 - 33", "answer": "1827"},
                  "31 * 60 = 1860\n1860 - 100 = 1760\n100 - 33 = 67\n1760 + 67 = 1827\nFINAL: 1827")
# First factor ends in 0: T61's partial products, never a one-line product.
FIRST_ZERO_ONE_LINE = ({"expression": "40 * 59 - 19", "answer": "2341"},
                       "40 * 59 = 2360\n2360 - 100 = 2260\n100 - 19 = 81\n2260 + 81 = 2341\nFINAL: 2341")


def computes_nothing(test, module):
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            test.assertIsInstance(node.op, ast.Add, f"{module.__name__} line {node.lineno}")  # Joining text only.
        if isinstance(node, ast.UnaryOp):  # `not`, or a negative index written as a literal.
            test.assertTrue(isinstance(node.op, ast.Not) or isinstance(node.operand, ast.Constant), node.lineno)
        test.assertNotIsInstance(node, ast.AugAssign)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            test.assertNotIn(node.func.id, {"eval", "exec", "int", "sum", "divmod", "pow", "abs", "round", "max",
                                            "min", "float", "ord"}, f"{module.__name__} line {node.lineno}")


class Routed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")

    def test_registered_on_t61s_recipe(self):
        for task, module, source, parent in (("T122", "fill_in_routed", "T121", "T121"),
                                             ("T123", "fill_in_complement_merged", "T120", "T120")):
            with self.subTest(task):
                self.assertEqual((recipe(task), CHANGES[task]), (recipe("T61"), CHANGES["T61"]))
                self.assertEqual((FORMAT_TASKS[task], SOURCES[task], PARENTS[task]), (module, (source,), parent))
                self.assertEqual(WARM_STARTS[task], "trace_sft")
                for registry in (FRESH_FROM_SOURCE, SEED_PAIRED_TASKS, REFERENCE_REWARD_TASKS, SOURCE_REQUIRED):
                    self.assertIn(task, registry)
        self.assertEqual(format_tools("fill_in_routed"), ("clean_trace_filter.py", "fill_in.py", "fill_in_complement.py",
                                                          "fill_in_partials.py", "fill_in_routed.py"))
        self.assertIn("fill_in_complement_merged.py", format_tools("fill_in_complement_merged"))
        self.assertEqual((controls_for("T122"), controls_for("T123")),
                         (("T120", "T121", "T122"), ("T116", "T120", "T122", "T123")))
        self.assertEqual((fr.ROUNDS, fm.ROUNDS), ((), ()))  # Nothing is sampled.
        self.assertEqual(fm.ORDER, fic.ORDER)

    def test_modules_compute_nothing(self):
        for module in (fr, fm):
            computes_nothing(self, module)

    def test_the_written_hundreds_digit_picks_the_tail(self):
        cases = ((H0, True), ((H0[0], H0_THROUGH), False), (OTHER, True), ((OTHER[0], OTHER_DIRECT), False),
                 (ONE_LINE_H0, True), (ONE_LINE_OTHER, True), (FIRST_ZERO_ONE_LINE, False))
        for (row, text), shape in cases:
            with self.subTest(text):
                self.assertEqual(fr.accepted(row, text), shape)
                self.assertFalse(fr.accepted({**row, "answer": row["answer"] + "1"}, text))
        # The digit is read from the trace, not from the question: a wrong product routes the trace as written.
        row = H0[0]
        self.assertEqual(fr.written_product(row["expression"], H0_THROUGH), "3040")
        self.assertTrue(fr.zero_hundreds("3040") and not fr.zero_hundreds("3990") and fr.zero_hundreds("1040"))
        self.assertFalse(fr.zero_hundreds("40"))
        self.assertIsNone(fr.written_product("42 * 95 - 35", ""))

    def test_t123_assembles_298_from_the_union_of_t120_and_t116(self):
        report, examples = self.collect(fm.FORMAT)
        hard = [item for item in examples if fic.HARD.fullmatch(item["expression"])]
        self.assertEqual((len(hard), len(examples)), (298, 1798))
        self.assertEqual(report["rounds"], [])
        self.assertNotIn("hard_from_parent", report)  # No fallback to T61's traces.
        self.assertEqual({run: v["covered"] for run, v in report["saved_corpora"].items()},
                         {fr.T120_RUN: 294, fr.T116_S43_RUN: 4, fr.T116_S42_RUN: 0})
        rows = {row["id"]: row for row in self.rows}
        for item in hard:  # Each trace is a saved trace, verbatim, that still passes T116's filter.
            self.assertTrue(fic.accepted(rows[item["id"]], item["completion"]))
            self.assertTrue(item["source"].startswith("corpus "))
        missing = {key for key, row in rows.items() if fic.HARD.fullmatch(row["expression"])} - {i["id"] for i in hard}
        self.assertEqual(missing, {"train_0131", "train_0943"})

    def test_t122_assembles_299_with_the_tail_its_product_calls_for(self):
        report, examples = self.collect(fr.FORMAT)
        hard = [item for item in examples if fr.HARD.fullmatch(item["expression"])]
        self.assertEqual((len(hard), len(examples)), (299, 1799))
        self.assertEqual({run: v["covered"] for run, v in report["saved_corpora"].items()},
                         {fr.T121_RUN: 35, fr.T120_RUN: 262, fr.T116_S43_RUN: 2, fr.T116_S42_RUN: 0})
        self.assertEqual(report["hard_from_parent"], [])
        rows = {row["id"]: row for row in self.rows}
        for item in hard:
            product = fr.written_product(item["expression"], item["completion"])
            tail = fp.accepted if fr.zero_hundreds(product) else fic.accepted
            self.assertTrue(tail(rows[item["id"]], item["completion"]), item["id"])
        self.assertEqual(sum(fr.zero_hundreds(fr.written_product(i["expression"], i["completion"])) for i in hard), 35)

    def collect(self, fmt):
        """Run `fill_in.collect` on the saved corpora in result/configs; no model is loaded when nothing is sampled."""
        with tempfile.TemporaryDirectory() as tmp, patch("group_model.load_model") as load:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
            report = fill_in.collect(fmt, KIT, adapter, T61_CORPUS, Path(tmp) / "out", 42)
            examples = [json.loads(line) for line in (Path(tmp) / "out" / fill_in.CORPUS_FILE).read_text().splitlines()]
            self.assertFalse(load.called)
        return report, examples

    def test_lineage_reaches_the_t61_corpus_through_several_runs(self):
        t120 = "12-09-00-52_C_sft-grpo-T120-fromT116-self-collected"  # T120 → T116 seed 43 → T61.
        self.assertEqual(fill_in.lineage_parent_corpus(RESULT, t120), T61_CORPUS)
        self.assertEqual(fm.parent_corpus(RESULT, t120), T61_CORPUS)
        self.assertFalse(fp.one_line("47 + 38"))  # Other templates are not multiply-subtract questions.


if __name__ == "__main__":
    unittest.main()
