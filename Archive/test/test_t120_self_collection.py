"""Check T120: T116's format and recipe, collected by a saved T116 adapter with one more sampling round."""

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
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import fill_in
import fill_in_complement as fic
import fill_in_complement_self as fcs
from group_recipes import (CHANGES, FORMAT_BASES, FORMAT_TASKS, FRESH_FROM_SOURCE, PARENTS, REFERENCE_REWARD_TASKS,
                           SEED_PAIRED_TASKS, SOURCE_REQUIRED, SOURCES, WARM_STARTS, controls_for, recipe)
from group_workflow import format_tools, read_rows

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T116_S43 = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43"


class SelfCollection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")

    def test_registered_as_t116_with_a_t116_source(self):
        self.assertEqual(recipe("T120"), recipe("T116"))
        self.assertEqual(CHANGES["T120"], CHANGES["T116"])
        self.assertEqual((SOURCES["T120"], PARENTS["T120"]), (("T116",), "T116"))
        self.assertEqual(FORMAT_TASKS["T120"], "fill_in_complement_self")
        self.assertEqual(FORMAT_BASES["fill_in_complement_self"], ("fill_in_complement",))
        self.assertEqual(format_tools("fill_in_complement_self"),
                         ("clean_trace_filter.py", "fill_in.py", "fill_in_complement.py", "fill_in_complement_self.py"))
        self.assertEqual(WARM_STARTS["T120"], "trace_sft")
        for registry in (FRESH_FROM_SOURCE, SEED_PAIRED_TASKS, REFERENCE_REWARD_TASKS, SOURCE_REQUIRED):
            self.assertIn("T120", registry)
        self.assertEqual(controls_for("T120"), ("T61", "T116", "T120"))

    def test_module_computes_nothing(self):
        tree = ast.parse(inspect.getsource(fcs))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):  # Path joins only.
                self.assertIsInstance(node.right, (ast.Constant, ast.Name, ast.Subscript))
                continue
            self.assertFalse(isinstance(node, (ast.BinOp, ast.AugAssign, ast.UnaryOp)), ast.dump(node)[:80])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {"eval", "exec", "int", "sum", "divmod", "pow", "abs", "round", "max",
                                                "min", "float", "ord"})

    def test_same_format_and_order_as_t116(self):
        self.assertEqual((fcs.ORDER, fcs.SHAPE_KEY), (fic.ORDER, fic.SHAPE_KEY))
        rows = {row["id"]: row for row in self.rows}
        corpus = [json.loads(line) for line in (RESULT / "configs" / T116_S43 / "sft-examples.jsonl").read_text().splitlines()]
        for item in corpus:
            row = rows[item["id"]]
            self.assertTrue(fcs.accepted(row, item["completion"]), item["id"])
            self.assertFalse(fcs.accepted({**row, "answer": row["answer"] + "1"}, item["completion"]), item["id"])
        hard = [item for item in corpus if fic.HARD.fullmatch(item["expression"])]
        self.assertEqual(len(hard), 294)
        for item in hard:
            prefix = fcs.opening(item["expression"], item["completion"])
            self.assertEqual(prefix, fic.opening(item["expression"], item["completion"]))
            self.assertTrue(item["completion"].startswith(prefix))

    def test_parent_corpus_is_the_t61_corpus_of_the_t116_run(self):
        path = fcs.parent_corpus(RESULT, T116_S43)
        self.assertEqual(path, RESULT / "configs" / T61 / "sft-examples.jsonl")
        self.assertEqual(len(fill_in.load_parent(path)), 1777)  # T61's 1,500 + 277 multiply-subtract traces.

    def collect(self, fmt, missing):
        """Run `fill_in.collect` with a stand-in sampler; every draw is kept except those for the `missing` IDs."""
        calls = []

        def fake_fill_in(_fmt, model, tok, rows, temperature):
            calls.append((len(rows), temperature))
            return [{"draft": "", "finished": True, "completion": "trace"} for _ in rows]

        with (tempfile.TemporaryDirectory() as tmp, patch.object(fill_in, "fill_in", fake_fill_in),
              patch.object(fill_in, "keep", lambda _fmt, row, text, tokens: row["id"] not in missing),
              patch.object(fill_in, "target_tokens", lambda tok, text: 1),
              patch("group_model.load_model", return_value=(None, None)), patch("peft.PeftModel.from_pretrained")):
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
            report = fill_in.collect(fmt, KIT, adapter, RESULT / "configs" / T61 / "sft-examples.jsonl",
                                     Path(tmp) / "out", 42)
        return calls, report

    def test_collection_adds_a_last_round_of_128_draws_at_1(self):
        self.assertEqual(fcs.ROUNDS, ((1, 0.0), (8, 0.7), (16, 1.0), (128, 1.0)))
        import fill_in_chunks, fill_in_fixed_chunks, fill_in_subtraction
        for module in (fill_in_subtraction, fic, fill_in_chunks, fill_in_fixed_chunks):  # T65, T116, T117, T118.
            self.assertFalse(hasattr(module, "ROUNDS"), module.__name__)
        hard = [row["id"] for row in self.rows if fic.HARD.fullmatch(row["expression"])]
        # Two questions left after the greedy round: only they are sampled again, in each later round.
        calls, report = self.collect(fcs.FORMAT, set(hard[:2]))
        self.assertEqual(calls, [(300, 0.0), (16, 0.7), (32, 1.0), (256, 1.0)])
        self.assertEqual([r["covered"] for r in report["rounds"]], [298] * 4)
        calls, _ = self.collect(fic.FORMAT, set(hard[:2]))
        self.assertEqual(calls, [(300, 0.0), (16, 0.7), (32, 1.0)])  # T116's three rounds.
        calls, report = self.collect(fcs.FORMAT, set())  # Nothing left after the greedy round: no more rounds.
        self.assertEqual((calls, report["by_template"]["DD * DD - DD"]["examples"]), ([(300, 0.0)], 300))

if __name__ == "__main__":
    unittest.main()
