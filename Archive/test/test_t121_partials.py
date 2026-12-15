"""Check T121: T61's format recollected by T115, the one-line product when the second factor ends in 0, and the
fallback to T61's traces."""

import ast
import csv
import inspect
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
RESULT = ARCHIVE.parent / "result"
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT), str(Path(__file__).resolve().parent)]

import fill_in
import fill_in_complement as fic
import fill_in_partials as fp
from group_recipes import (CHANGES, FORMAT_TASKS, FRESH_FROM_SOURCE, PARENTS, REFERENCE_REWARD_TASKS,
                           SEED_PAIRED_TASKS, SOURCE_REQUIRED, SOURCES, WARM_STARTS, controls_for, recipe)
from group_workflow import format_tools, read_rows
from test_t117_fill_in_chunks import FakeTokenizer

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T61_CORPUS = RESULT / "configs" / T61 / "sft-examples.jsonl"
T115_S43 = "12-07-22-30_E_training-curriculum-T115-fromT61-seed43"
T115_S43_Q25 = RESULT / "evaluations/train/12-07-23-02_F_prompt-generation-Q25-fromT115-greedy-train/predictions.jsonl"

PARTIALS = ({"expression": "42 * 95 - 35", "answer": "3955"},
            "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 35 = 3955\nFINAL: 3955")
ONE_LINE = ({"expression": "31 * 60 - 33", "answer": "1827"}, "31 * 60 = 1860\n1860 - 33 = 1827\nFINAL: 1827")
# Only the first factor ends in 0: T61 and T115 split the second factor as usual.
FIRST_ZERO = ({"expression": "40 * 59 - 19", "answer": "2341"},
              "40 * 50 = 2000\n40 * 9 = 360\n2000 + 360 = 2360\n2360 - 19 = 2341\nFINAL: 2341")


class Partials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")
        cls.parent = fill_in.load_parent(T61_CORPUS)

    def test_registered_as_t61_with_a_t115_source(self):
        self.assertEqual(recipe("T121"), recipe("T61"))
        self.assertEqual(CHANGES["T121"], CHANGES["T61"])
        self.assertEqual((SOURCES["T121"], PARENTS["T121"]), (("T115",), "T115"))
        self.assertEqual(FORMAT_TASKS["T121"], "fill_in_partials")
        self.assertEqual(format_tools("fill_in_partials"), ("clean_trace_filter.py", "fill_in.py", "fill_in_partials.py"))
        self.assertEqual(WARM_STARTS["T121"], "trace_sft")
        for registry in (FRESH_FROM_SOURCE, SEED_PAIRED_TASKS, REFERENCE_REWARD_TASKS, SOURCE_REQUIRED):
            self.assertIn("T121", registry)
        self.assertEqual(controls_for("T121"), ("T61", "T115", "T121"))
        self.assertEqual(fp.ROUNDS, ((1, 0.0), (8, 0.7), (16, 1.0), (128, 1.0)))
        self.assertTrue(fp.PARENT_FALLBACK)
        self.assertFalse(hasattr(fic, "PARENT_FALLBACK"))  # T116 and T120 keep only collected hard traces.

    def test_module_computes_nothing(self):
        tree = ast.parse(inspect.getsource(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp):
                self.assertIsInstance(node.op, ast.Add, f"line {node.lineno}")  # Joining text only.
                for side in (node.left, node.right):
                    self.assertFalse(isinstance(side, ast.Call) and getattr(side.func, "id", "") == "int",
                                     f"int() in a sum at line {node.lineno}")
            self.assertFalse(isinstance(node, ast.AugAssign) or (isinstance(node, ast.UnaryOp)
                             and not isinstance(node.op, ast.Not)), ast.dump(node)[:80])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {"eval", "exec", "sum", "divmod", "pow", "abs", "round", "max", "min",
                                                "float", "ord"})
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imported |= {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
        self.assertFalse(imported & {"partial_product_traces", "split_subtraction"})  # Level-3 verifiers.

    def test_the_second_factor_sets_the_shape(self):
        for (row, text), shape in ((PARTIALS, True), (ONE_LINE, True), (FIRST_ZERO, True)):
            with self.subTest(row["expression"]):
                self.assertEqual(fp.accepted(row, text), shape)
                self.assertTrue(fp.partials_shape(row["expression"], text))  # Reads no label.
                self.assertFalse(fp.accepted({**row, "answer": row["answer"] + "1"}, text))
        row, _ = ONE_LINE  # The partial products with a `* 0` line are not the shape when the second factor ends in 0.
        self.assertFalse(fp.accepted(row, "31 * 60 = 1860\n31 * 0 = 0\n1860 + 0 = 1860\n1860 - 33 = 1827\nFINAL: 1827"))
        row, _ = FIRST_ZERO  # A one-line product is not the shape when only the first factor ends in 0.
        self.assertFalse(fp.accepted(row, "40 * 59 = 2360\n2360 - 19 = 2341\nFINAL: 2341"))
        row, text = ONE_LINE
        for bad in (text.replace("1860 - 33", "1860 - 34"), text.replace("1860 - 33", "1850 - 33"),
                    text.replace("31 * 60", "31 * 6"), text.replace("FINAL: 1827", "FINAL: 1828")):
            with self.subTest(bad):
                self.assertFalse(fp.accepted(row, bad))

    def test_t61_traces_keep_their_place_except_where_t61_had_no_one_line_product(self):
        rows = {row["id"]: row for row in self.rows}
        kept = [key for key, text in self.parent.items() if fp.accepted(rows[key], text)]
        hard = [key for key in self.parent if fp.HARD.fullmatch(rows[key]["expression"])]
        second_zero = [key for key in hard if fp.one_line(rows[key]["expression"])]
        self.assertEqual((len(self.parent), len(hard), len(second_zero)), (1777, 277, 7))
        self.assertEqual(set(self.parent) - set(kept), set(second_zero))  # Their `* 0` traces leave; nothing else.

    def test_fill_in_writes_the_one_line_product_from_the_operands(self):
        row, text = ONE_LINE
        partial_row, partial_text = PARTIALS
        script = iter([[("31 * 6 = 186\nwrong\nFINAL: 1", True), (partial_text, True)],
                       [("1860\n", False)], [("1827\n", False)], [("1827", True)]])
        prompts = []

        def generate(model, tok, texts, temperature, max_new_tokens):
            prompts.append(texts)
            return next(script)

        with patch.object(fill_in, "_generate", generate):
            first, second = fp.fill_in(None, FakeTokenizer(), [row, partial_row], 0.0)
        self.assertEqual(first["completion"], text)  # The draft's own first line is not used.
        self.assertEqual(second["completion"], partial_text)  # The whole reply is kept as written.
        self.assertEqual(prompts[1], ["<chat>31 * 60 = "])
        self.assertEqual(prompts[2], ["<chat>31 * 60 = 1860\n1860 - 33 = "])
        self.assertEqual(prompts[3], ["<chat>31 * 60 = 1860\n1860 - 33 = 1827\nFINAL: "])

    def test_corpus_falls_back_to_t61_and_covers_299_from_t115s_greedy_replies(self):
        """T115 seed 43's saved greedy training replies stand in for the collection's first round."""
        replies = {item["id"]: item["completion"] for item in map(json.loads, T115_S43_Q25.read_text().splitlines())}
        found = {row["id"]: {"completion": replies[row["id"]], "round": 1} for row in self.rows
                 if fp.HARD.fullmatch(row["expression"]) and fp.accepted(row, replies[row["id"]])}
        self.assertEqual(len(found), 296)
        examples = fill_in.build_corpus(fp.FORMAT, self.rows, self.parent, found)
        hard = [item for item in examples if fp.HARD.fullmatch(item["expression"])]
        self.assertEqual((len(examples), len(hard)), (1799, 299))
        self.assertEqual(sum(item["source"] == "T61 corpus" for item in hard), 3)
        self.assertEqual(sum(fp.one_line(item["expression"]) for item in hard), 26)
        self.assertTrue(all(fp.accepted({"expression": item["expression"], "answer": label}, item["completion"])
                            for item in examples
                            for label in [next(r["answer"] for r in self.rows if r["id"] == item["id"])]))
        # Without the fallback (T116's rule) the uncovered hard questions leave the set.
        plain = fill_in.build_corpus(fic.FORMAT, self.rows, self.parent, {})
        self.assertFalse(any(fic.HARD.fullmatch(item["expression"]) for item in plain))

    def test_collection_reports_the_fallback_and_drops_unfinished_drafts(self):
        """`fill_in.collect` end to end: four rounds over the uncovered questions; the report names the fallbacks."""
        import tempfile
        rows = {row["id"]: row for row in self.rows}
        hard = [key for key, row in rows.items() if fp.HARD.fullmatch(row["expression"])]
        keep = {key for key in hard if fp.one_line(rows[key]["expression"])}  # Only one-line products are collected.
        calls = []

        def fake_fill_in(fmt, model, tok, batch, temperature):
            calls.append((len(batch), temperature))
            return [{"draft": "", "finished": True, "completion": "trace" if row["id"] in keep else None}
                    for row in batch]

        with (tempfile.TemporaryDirectory() as tmp, patch.object(fill_in, "fill_in", fake_fill_in),
              patch.object(fill_in, "keep", lambda fmt, row, text, tokens: text is not None),
              patch.object(fill_in, "target_tokens", lambda tok, text: 1),
              patch("group_model.load_model", return_value=(None, None)), patch("peft.PeftModel.from_pretrained")):
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
            report = fill_in.collect(fp.FORMAT, KIT, adapter, T61_CORPUS, Path(tmp) / "out", 42)
        left = 300 - len(keep)
        self.assertEqual(calls, [(300, 0.0), (8 * left, 0.7), (16 * left, 1.0), (128 * left, 1.0)])
        fallback = [key for key in hard if key in self.parent and not fp.one_line(rows[key]["expression"])]
        self.assertEqual((len(keep), report["hard_from_parent"]), (26, sorted(fallback)))
        self.assertEqual(report["by_template"]["DD * DD - DD"]["examples"], 26 + 270)

    def test_both_factors_ending_in_0_and_unfinished_drafts(self):
        row = {"expression": "40 * 80 - 22", "answer": "3178"}
        self.assertTrue(fp.accepted(row, "40 * 80 = 3200\n3200 - 22 = 3178\nFINAL: 3178"))
        _, partial_text = PARTIALS
        partial_row, _ = PARTIALS
        with patch.object(fill_in, "_generate", lambda *args: [(partial_text, False)]):
            (candidate,) = fp.fill_in(None, FakeTokenizer(), [partial_row], 0.0)
        self.assertIsNone(candidate["completion"])  # A draft cut at 128 tokens is not kept.

    def test_parent_corpus_is_the_t61_corpus_of_the_t115_run(self):
        self.assertEqual(fp.parent_corpus(RESULT, T115_S43), T61_CORPUS)


if __name__ == "__main__":
    unittest.main()
