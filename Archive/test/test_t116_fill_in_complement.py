"""Check T116's fill-in collection and Level-2 filter for the subtraction through the hundred, without a model."""

import ast
import inspect
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
RESULT = ARCHIVE.parent / "result"
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import fill_in
import fill_in_complement as fic
import fill_in_subtraction as fis
from group_recipes import FORMAT_PROBES, FORMAT_TASKS, SOURCES, recipe
from group_workflow import read_rows

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T61_CORPUS = RESULT / "configs" / T61 / "sft-examples.jsonl"
DRAFT = "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 35 = 3955\nFINAL: 3955"
OPEN = "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990"
TRACE = OPEN + "\n3990 - 100 = 3890\n100 - 35 = 65\n3890 + 65 = 3955\nFINAL: 3955"


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "<chat>"


class FillInComplement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")
        cls.parent = fill_in.load_parent(T61_CORPUS)
        cls.row = next(row for row in cls.rows if row["expression"] == "42 * 95 - 35")

    def test_modules_compute_no_intermediate_values(self):
        for module in (fill_in, fic, fis):
            tree = ast.parse(inspect.getsource(module))
            for node in ast.walk(tree):
                if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(
                        node.op, (ast.Mult, ast.Sub, ast.Pow, ast.FloorDiv, ast.Mod, ast.MatMult)):
                    self.fail(f"{module.__name__}: arithmetic {type(node.op).__name__} at line {node.lineno}")
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):  # Only Path joins.
                    self.assertIsInstance(node.right, (ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.JoinedStr))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {"eval", "exec", "sum", "divmod", "pow", "abs", "round", "max", "min"},
                                     f"{module.__name__} line {node.lineno}")
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):  # Text, counters and seeds only.
                    for side in (node.left, node.right):
                        self.assertFalse(isinstance(side, ast.Call) and getattr(side.func, "id", "") == "int",
                                         f"{module.__name__}: int() in a sum at line {node.lineno}")
            imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            imported |= {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
            self.assertFalse(imported & {"partial_product_traces", "split_subtraction"})  # Level-3 verifiers.
        self.assertEqual((FORMAT_TASKS["T116"], FORMAT_PROBES["Q26"]), ("fill_in_complement", "T116"))
        self.assertEqual((SOURCES["T116"], SOURCES["Q26"]), (("T61",), ("T61",)))
        self.assertEqual(recipe("T116"), recipe("T61"))

    def test_filter_keeps_only_the_three_lines_in_order_with_the_supplied_answer(self):
        self.assertTrue(fic.accepted(self.row, TRACE))
        self.assertFalse(fic.accepted(self.row, DRAFT))  # T61's single subtraction is not the T116 shape.
        self.assertFalse(fic.accepted(self.row, TRACE.replace("3955", "3965")))
        swapped = TRACE.replace("3990 - 100 = 3890\n100 - 35 = 65", "100 - 35 = 65\n3990 - 100 = 3890")
        self.assertFalse(fic.accepted(self.row, swapped))  # The person's order: S - 100 first.
        self.assertFalse(fic.accepted(self.row, TRACE.replace("3890 + 65", "3880 + 65")))  # Broken copy of X.
        self.assertFalse(fic.accepted(self.row, TRACE.replace("3890 + 65", "3890 + 66")))  # Broken copy of K.
        self.assertFalse(fic.accepted(self.row, TRACE.replace("100 - 35", "100 - 36")))  # Wrong operand.
        self.assertFalse(fic.accepted(self.row, TRACE.replace("3990 - 100", "3990 - 90")))  # Wrong constant.
        self.assertFalse(fic.accepted(self.row, TRACE.replace("42 * 5 = 210", "42 * 6 = 252")))  # Not a surface split.
        # Wrong intermediate values with the right label pass: the filter checks shape and the final answer only.
        wrong_steps = OPEN + "\n3990 - 100 = 3790\n100 - 35 = 165\n3790 + 165 = 3955\nFINAL: 3955"
        self.assertTrue(fic.accepted(self.row, wrong_steps))
        self.assertTrue(fic.complement_shape(self.row["expression"], TRACE.replace("3955", "3956")))  # Reads no label.
        self.assertFalse(fis.accepted(self.row, TRACE))  # The formats do not overlap.

    def test_one_line_product_form_when_a_factor_ends_in_zero(self):
        row = next(r for r in self.rows if r["expression"] == "31 * 60 - 33")
        text = "31 * 60 = 1860\n1860 - 100 = 1760\n100 - 33 = 67\n1760 + 67 = 1827\nFINAL: 1827"
        self.assertEqual(row["answer"], "1827")
        self.assertTrue(fic.accepted(row, text))
        self.assertTrue(fic.accepted(row, text.replace("31 * 60", "60 * 31")))  # Either factor order.
        self.assertFalse(fic.accepted(row, text.replace("31 * 60", "31 * 61")))  # Not the operands.
        self.assertFalse(fic.accepted(row, text.replace("FINAL: 1827", "FINAL: 1828")))
        self.assertEqual(fic.opening(row["expression"], "31 * 60 = 1860\n1860 - 33 = 1827\nFINAL: 1827"),
                         "31 * 60 = 1860\n1860 - 100 = ")
        self.assertFalse(fic.accepted(self.row, "42 * 95 = 3990" + TRACE[len(OPEN):]))  # Neither factor ends in 0.

    def test_inserted_text_is_copied_model_output_the_operand_or_the_constant(self):
        expression = self.row["expression"]
        prefix = fic.opening(expression, DRAFT)
        self.assertEqual(prefix, OPEN + "\n3990 - 100 = ")
        prefix = fic.next_prefix(expression, prefix, ["3890"])
        self.assertEqual(prefix, OPEN + "\n3990 - 100 = 3890\n100 - 35 = ")
        prefix = fic.next_prefix(expression, prefix, ["3890", "65"])
        self.assertEqual(prefix, OPEN + "\n3990 - 100 = 3890\n100 - 35 = 65\n3890 + 65 = ")
        prefix = fic.next_prefix(expression, prefix, ["3890", "65", "3955"])
        self.assertEqual(prefix + "3955", TRACE)
        # On every T61 trace: each number inserted before a blank was written by T61 earlier, is c or is 100.
        for key, draft in self.parent.items():
            row = next(r for r in self.rows if r["id"] == key)
            if row["expression"].count(" * ") != 1 or " - " not in row["expression"] or "(" in row["expression"]:
                continue
            prefix = fic.opening(row["expression"], draft)
            if prefix is None:
                continue
            values = ["7001", "8002", "9003"]  # Stand-ins for the model's blanks.
            for count in (1, 2, 3):
                before = prefix
                prefix = fic.next_prefix(row["expression"], prefix, values[:count])
                written = set(re.findall(r"\d+", before + values[count - 1]))
                inserted = set(re.findall(r"\d+", prefix[len(before):]))
                self.assertLessEqual(inserted, written | {row["expression"].split(" - ")[1], "100"}, key)
        self.assertIsNone(fic.opening(expression, "The answer is 3955."))
        self.assertFalse(fic.keep_draft("42 * 95 - 30"))  # Every subtrahend uses the three lines.

    def test_fill_in_continues_the_models_own_reply_four_blanks(self):
        script = iter([[(DRAFT, True), (DRAFT, True)], [("3890\n", False), ("3890 + 1\n", False)],
                       [("65\n", False)], [("3955\n", False)], [("3955", True)]])
        with patch.object(fill_in, "_generate", lambda *args: next(script)):
            good, broken = fic.fill_in(None, FakeTokenizer(), [self.row, self.row], 0.0)
        self.assertEqual(good["completion"], TRACE)
        self.assertIsNone(broken["completion"])  # A blank must hold one number ending at a line break.
        script = iter([[(DRAFT, True)], [("3890\n", False)], [("65\n", False)], [("3955\n", False)], [("3955", False)]])
        with patch.object(fill_in, "_generate", lambda *args: next(script)):
            (cut,) = fic.fill_in(None, FakeTokenizer(), [self.row], 0.7)
        self.assertIsNone(cut["completion"])  # The final blank must end the reply.

    def test_corpus_takes_t61_traces_and_collected_hard_traces_only(self):
        found = {self.row["id"]: {"completion": TRACE, "round": 1}}
        examples = fill_in.build_corpus(fic, self.rows, self.parent, found, 42)
        self.assertEqual(len(examples), 1501)
        self.assertEqual([e["source"] for e in examples if e["id"] == self.row["id"]], ["fill-in round 1"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / fic.CORPUS_FILE
            path.write_text("".join(json.dumps(e) + "\n" for e in examples))
            _, summary = fic.load_examples(self.rows, path)
            self.assertEqual((summary["examples"], summary["by_template"]["DD * DD - DD"]), (1501, 1))
            bad = [dict(e, completion=DRAFT) if e["id"] == self.row["id"] else e for e in examples]
            path.write_text("".join(json.dumps(e) + "\n" for e in bad))
            with self.assertRaisesRegex(ValueError, "T116 example .* fails the Level-2 filter"):
                fic.load_examples(self.rows, path)

    def test_adoption_counts_the_new_shape(self):
        other = next(r for r in self.rows if r["expression"] == "31 * 60 - 33")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text(json.dumps({"id": self.row["id"], "completion": TRACE}) + "\n"
                            + json.dumps({"id": other["id"], "completion": "31 * 60 = 1860\n1860 - 33 = 1827\nFINAL: 1827",
                                          "finished": False}) + "\n")
            counts = fic.adoption(self.rows, path)["DD * DD - DD"]
        self.assertEqual(counts, {"questions": 2, "complement_shape": 1, "unfinished": 1})


if __name__ == "__main__":
    unittest.main()
