"""Check T125: the last step chosen by whether the written product's subtraction borrows, its corpus and its gate."""

import ast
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
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT), str(Path(__file__).resolve().parent)]

import fill_in
import fill_in_borrow_routed as fb
import fill_in_complement as fic
import fill_in_partials as fp
import fill_in_routed as fr
from group_recipes import (CHANGES, FORMAT_TASKS, FRESH_FROM_SOURCE, REFERENCE_REWARD_TASKS, SEED_PAIRED_TASKS,
                           SOURCES, controls_for, recipe)
from group_workflow import read_rows
from test_t122_routed import computes_nothing

T61_CORPUS = RESULT / "configs" / "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage" / "sft-examples.jsonl"
# 32 * 95 - 53: product 3040, 40 < 53, a borrow: through the hundred (the case T116 wrote as 3087).
BORROW = ({"expression": "32 * 95 - 53", "answer": "2987"},
          "32 * 90 = 2880\n32 * 5 = 160\n2880 + 160 = 3040\n3040 - 100 = 2940\n100 - 53 = 47\n2940 + 47 = 2987\nFINAL: 2987")
BORROW_DIRECT = "32 * 90 = 2880\n32 * 5 = 160\n2880 + 160 = 3040\n3040 - 53 = 2987\nFINAL: 2987"
# 42 * 95 - 35: product 3990, 90 >= 35, no borrow: T61's single subtraction.
NO_BORROW = ({"expression": "42 * 95 - 35", "answer": "3955"},
             "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 35 = 3955\nFINAL: 3955")
NO_BORROW_THROUGH = ("42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 100 = 3890\n100 - 35 = 65\n"
                     "3890 + 65 = 3955\nFINAL: 3955")
# 31 * 60 - 33: one-line product 1860, 60 >= 33: single subtraction; 31 * 60 - 90: 60 < 90, through the hundred.
ONE_LINE_NO_BORROW = ({"expression": "31 * 60 - 33", "answer": "1827"}, "31 * 60 = 1860\n1860 - 33 = 1827\nFINAL: 1827")
ONE_LINE_BORROW = ({"expression": "31 * 60 - 90", "answer": "1770"},
                   "31 * 60 = 1860\n1860 - 100 = 1760\n100 - 90 = 10\n1760 + 10 = 1770\nFINAL: 1770")


class BorrowRouted(unittest.TestCase):
    def test_registered(self):
        settings = recipe("T125")
        self.assertEqual((settings.sft_epochs, settings.scale_rewards, settings.reward, settings.temperature),
                         (2, False, "correctness", 0.85))
        self.assertEqual(settings.lr, recipe("T61").lr)
        self.assertEqual((FORMAT_TASKS["T125"], SOURCES["T125"]), ("fill_in_borrow_routed", ("T121",)))
        for registry in (FRESH_FROM_SOURCE, SEED_PAIRED_TASKS, REFERENCE_REWARD_TASKS):
            self.assertIn("T125", registry)
        self.assertEqual(controls_for("T125"), ("T120", "T121", "T124", "T125"))
        self.assertEqual((fb.ROUNDS, fb.SOURCE_CORPORA), ((), fr.SOURCE_CORPORA))

    def test_module_computes_nothing(self):
        computes_nothing(self, fb)

    def test_the_written_borrow_picks_the_tail(self):
        cases = ((BORROW, True), ((BORROW[0], BORROW_DIRECT), False), (NO_BORROW, True),
                 ((NO_BORROW[0], NO_BORROW_THROUGH), False), (ONE_LINE_NO_BORROW, True), (ONE_LINE_BORROW, True))
        for (row, text), shape in cases:
            with self.subTest(text):
                self.assertEqual(fb.accepted(row, text), shape)
                self.assertFalse(fb.accepted({**row, "answer": row["answer"] + "1"}, text))
        self.assertTrue(fb.borrows("32 * 95 - 53", "3040") and fb.borrows("31 * 60 - 90", "1860"))
        self.assertFalse(fb.borrows("42 * 95 - 35", "3990") or fb.borrows("42 * 95 - 90", "3990"))  # Equal: no borrow.
        self.assertTrue(fb.borrows("13 * 21 - 74", "273") and not fb.borrows("13 * 24 - 05", "312"))
        self.assertFalse(fb.borrows("32 * 95 - 53", "9"))  # A one-digit product is never read as a borrow.

    def test_corpus_covers_299_with_both_branches(self):
        with tempfile.TemporaryDirectory() as tmp, patch("group_model.load_model") as load:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
            report = fill_in.collect(fb.FORMAT, KIT, adapter, T61_CORPUS, Path(tmp) / "out", 42)
            examples = [json.loads(l) for l in (Path(tmp) / "out" / fill_in.CORPUS_FILE).read_text().splitlines()]
            self.assertFalse(load.called)
        hard = [item for item in examples if fb.HARD.fullmatch(item["expression"])]
        self.assertEqual((len(hard), len(examples)), (299, 1799))
        borrow = [i for i in hard if fb.borrows(i["expression"], fr.written_product(i["expression"], i["completion"]))]
        self.assertEqual((len(borrow), len(hard) - len(borrow)), (174, 125))
        rows = {row["id"]: row for row in read_rows(KIT / "train.csv")}
        for item in hard:
            tail = fic.accepted if item in borrow else fp.accepted
            self.assertTrue(tail(rows[item["id"]], item["completion"]), item["id"])
        missing = {k for k, r in rows.items() if fb.HARD.fullmatch(r["expression"])} - {i["id"] for i in hard}
        self.assertEqual(missing, {"train_0943"})

    def test_adoption_counts_each_branch_and_the_gate_reads_them(self):
        rows = [{"id": "a", "expression": BORROW[0]["expression"]}, {"id": "b", "expression": NO_BORROW[0]["expression"]},
                {"id": "c", "expression": NO_BORROW[0]["expression"]}, {"id": "d", "expression": "47 + 38"}]
        traces = [("a", BORROW[1]), ("b", NO_BORROW[1]), ("c", NO_BORROW_THROUGH), ("d", "47 + 38 = 85\nFINAL: 85")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text("".join(json.dumps({"id": k, "completion": t}) + "\n" for k, t in traces))
            report = fb.adoption(rows, path)
        branches = report["DD * DD - DD"]["branches"]
        self.assertEqual((branches["borrow"], branches["no_borrow"]),
                         ({"questions": 1, "in_shape": 1}, {"questions": 2, "in_shape": 1}))
        from group_workflow import branch_gate_problem
        self.assertIn("no_borrow branch's shape on 1/2", branch_gate_problem("T125", fb, report))
        branches["no_borrow"]["in_shape"] = 2
        self.assertIsNone(branch_gate_problem("T125", fb, report))
        branches["no_product"]["questions"] = 3  # Too many completions without a readable product.
        self.assertIn("no readable product on 3", branch_gate_problem("T125", fb, report))
        branches["no_product"]["questions"] = 0
        branches["borrow"]["questions"] = 0  # A branch the model never takes fails the gate too.
        self.assertIn("borrow branch", branch_gate_problem("T125", fb, report))
        import fill_in_complement
        self.assertIsNone(branch_gate_problem("T116", fill_in_complement, report))  # Other formats: no branch gate.
        self.assertEqual((fb.SFT_GATE, fb.BRANCH_GATE), (296, 0.85))

if __name__ == "__main__":
    unittest.main()
