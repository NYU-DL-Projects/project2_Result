"""Check T65's fill-in collection and Level-2 filter for the split last subtraction, without a model."""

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

import clean_trace_filter as ctf
import fill_in_subtraction as fis
from group_recipes import FORMAT_TASKS, recipe, template_of
from group_workflow import read_rows

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T61_CORPUS = RESULT / "configs" / T61 / "sft-examples.jsonl"
DRAFT = "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 35 = 3955\nFINAL: 3955"
SPLIT = "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 30 = 3960\n3960 - 5 = 3955\nFINAL: 3955"


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "<chat>"


class FillInSubtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")
        cls.by_id = {row["id"]: row for row in cls.rows}
        cls.parent = fis.load_parent(T61_CORPUS)
        cls.row = next(row for row in cls.rows if row["expression"] == "42 * 95 - 35")

    def test_module_computes_no_intermediate_values(self):
        tree = ast.parse(inspect.getsource(fis) + "\n" + inspect.getsource(fis.engine))  # The shared engine too.
        arithmetic = (ast.Mult, ast.Sub, ast.Pow, ast.FloorDiv, ast.Mod, ast.MatMult)
        for node in ast.walk(tree):
            if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, arithmetic):
                self.fail(f"Arithmetic operator {type(node.op).__name__} at line {node.lineno}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):  # Only Path joins.
                self.assertIsInstance(node.right, (ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.JoinedStr))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {"eval", "exec", "sum", "divmod", "pow", "abs", "round", "max", "min"},
                                 f"line {node.lineno}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):  # Text, offsets and seeds only.
                for side in (node.left, node.right):
                    self.assertFalse(isinstance(side, ast.Call) and getattr(side.func, "id", "") == "int",
                                     f"int() in a sum at line {node.lineno}")
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imported |= {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
        # partial_product_traces and the T44 split_subtraction module recompute equations in Python (Level 3).
        self.assertFalse(imported & {"partial_product_traces", "split_subtraction"})
        self.assertEqual(FORMAT_TASKS["T65"], "fill_in_subtraction")

    def test_filter_keeps_only_the_tens_first_split_with_the_supplied_answer(self):
        self.assertTrue(fis.accepted(self.row, SPLIT))
        self.assertFalse(fis.accepted(self.row, DRAFT))  # T61's single subtraction is not the T65 shape.
        self.assertFalse(fis.accepted(self.row, SPLIT.replace("3955", "3965")))
        ones_first = SPLIT.replace("3990 - 30 = 3960\n3960 - 5", "3990 - 5 = 3985\n3985 - 30")
        self.assertFalse(fis.accepted(self.row, ones_first))
        self.assertFalse(fis.accepted(self.row, SPLIT.replace("3960 - 5", "3961 - 5")))  # Broken copy of X.
        self.assertTrue(fis.split_shape(self.row["expression"], SPLIT.replace("3955", "3956")))  # Reads no label.
        # A subtrahend ending in 0 keeps T61's single subtraction.
        tens = next(r for r in self.rows if ctf.HARD.fullmatch(r["expression"]) and r["expression"].endswith("0")
                    and r["id"] in self.parent)
        self.assertTrue(fis.accepted(tens, self.parent[tens["id"]]))
        # The five unchanged templates keep their T61 traces.
        other = next(r for r in self.rows if not ctf.HARD.fullmatch(r["expression"]) and r["id"] in self.parent)
        self.assertTrue(fis.accepted(other, self.parent[other["id"]]))

    def test_one_line_product_form_when_a_factor_ends_in_zero(self):
        # Fixtures are built with Python arithmetic here, in the test only; the module never computes them.
        rows = [r for r in self.rows if (m := ctf.HARD.fullmatch(r["expression"])) and m[2].endswith("0")]
        self.assertEqual(len(rows), 26)
        for row in rows:
            a, b, c = ctf.HARD.fullmatch(row["expression"]).groups()
            product = int(a) * int(b)
            if c.endswith("0"):
                text = f"{a} * {b} = {product}\n{product} - {c} = {row['answer']}\nFINAL: {row['answer']}"
                draft_line = text.split("\n")[1]
            else:
                middle = product - int(c[0] + "0")
                text = (f"{a} * {b} = {product}\n{product} - {c[0]}0 = {middle}\n{middle} - {c[1]} = {row['answer']}"
                        f"\nFINAL: {row['answer']}")
                self.assertEqual(fis.opening(row["expression"], f"{a} * {b} = {product}\n{product} - {c} = 1\nFINAL: 1"),
                                 f"{a} * {b} = {product}\n{product} - {c[0]}0 = ")
            with self.subTest(row["id"]):
                self.assertTrue(fis.accepted(row, text))
                self.assertFalse(fis.accepted(row, text.replace(f"{a} * {b}", f"{b} * {a} * 1")))
        # A one-line product of factors that both end in a nonzero digit is not the T65 shape.
        direct = "42 * 95 = 3990\n3990 - 30 = 3960\n3960 - 5 = 3955\nFINAL: 3955"
        self.assertFalse(fis.accepted(self.row, direct))
        self.assertIsNone(fis.opening(self.row["expression"], "42 * 95 = 3990\n3990 - 35 = 3955\nFINAL: 3955"))

    def test_inserted_text_is_copied_model_output_or_a_surface_split(self):
        checked = 0
        for key, text in self.parent.items():
            row = self.by_id[key]
            match = ctf.HARD.fullmatch(row["expression"])
            if not match or match[3].endswith("0"):
                continue
            prefix = fis.opening(row["expression"], text)
            self.assertIsNotNone(prefix, key)
            draft_lines = text.split("\n")[:3]
            self.assertTrue(prefix.startswith("\n".join(draft_lines) + "\n"))
            written = set(re.findall(r"\d+", "\n".join(draft_lines)))
            surface = {match[3][0] + "0", match[3][1]}
            inserted = prefix[len("\n".join(draft_lines)):]
            self.assertLessEqual(set(re.findall(r"\d+", inserted)), written | surface, key)
            later = fis.after_second_blank(fis.after_first_blank(row["expression"], prefix, "777"), "888")
            self.assertLessEqual(set(re.findall(r"\d+", later[len(prefix):])), {"777", "888", match[3][1]})
            checked += 1
        self.assertGreater(checked, 200)

    def test_fill_in_continues_the_models_own_reply_one_blank_at_a_time(self):
        calls = []

        def scripted(model, tok, texts, temperature, max_new_tokens):
            calls.append((list(texts), max_new_tokens))
            if max_new_tokens == 128:
                return [(DRAFT, True), ("no working at all\nFINAL: 1", True)]
            step = len(calls) - 1
            return [(reply, step == 3) for reply in {1: ["3960\n3960 - 5"], 2: ["3955\nFINAL"], 3: ["3955"]}[step]]

        with patch.object(fis.engine, "_generate", scripted):
            first, second = fis.fill_in(None, FakeTokenizer(), [self.row, self.row], 0.0)
        self.assertEqual(first["completion"], SPLIT)
        self.assertTrue(fis.accepted(self.row, first["completion"]))
        self.assertIsNone(second["completion"])  # No partial-product sum line, so no blank is offered.

        # Drafts for a subtrahend ending in 0 are taken whole when finished; a blank that is not a lone number, or a
        # final blank that does not end the reply, drops the draw.
        tens = next(r for r in self.rows if ctf.HARD.fullmatch(r["expression"]) and r["expression"].endswith("0")
                    and r["id"] in self.parent)
        script = iter([[(self.parent[tens["id"]], True), (self.parent[tens["id"]], False), (DRAFT, True), (DRAFT, True)],
                       [("3960.5\n", False), ("3960\n", False)], [("3955\n", False)], [("3955 and more", False)]])
        with patch.object(fis.engine, "_generate", lambda *args: next(script)):
            whole, cut, bad_first, bad_final = fis.fill_in(None, FakeTokenizer(), [tens, tens, self.row, self.row], 0.7)
        self.assertEqual((whole["completion"], cut["completion"]), (self.parent[tens["id"]], None))
        self.assertIsNone(bad_first["completion"])
        self.assertIsNone(bad_final["completion"])
        self.assertEqual((fis.blank("3955", last=True), fis.blank("3955\n"), fis.blank("39a")), ("3955", "3955", None))
        self.assertEqual([size for _, size in calls], [128, 8, 8, 8])
        self.assertEqual(calls[1][0], ["<chat>" + "42 * 90 = 3780\n42 * 5 = 210\n3780 + 210 = 3990\n3990 - 30 = "])
        self.assertEqual(calls[3][0], ["<chat>" + SPLIT[:SPLIT.index("FINAL: ") + len("FINAL: ")]])

    def test_corpus_takes_t61_traces_and_collected_hard_traces_only(self):
        hard = fis.hard_ids(self.rows)
        self.assertEqual(len(hard), 300)
        empty = fis.build_corpus(self.rows, self.parent, {})
        self.assertEqual(len(empty), 1500)
        self.assertFalse(fis.coverage(self.rows, empty)["gate_passed"])
        found = {self.row["id"]: {"completion": SPLIT, "round": 1}}
        corpus = fis.build_corpus(self.rows, self.parent, found)
        self.assertEqual(len(corpus), 1501)
        self.assertEqual([e for e in corpus if e["id"] == self.row["id"]][0]["source"], "fill-in round 1")
        self.assertEqual(corpus, sorted(corpus, key=lambda e: ctf.trace_rank(42, "t65-order", e["id"])))
        with TemporaryDirectory() as temp:
            path = Path(temp) / fis.CORPUS_FILE
            path.write_text("".join(json.dumps(e) + "\n" for e in corpus))
            examples, summary = fis.load_examples(self.rows, path)
            self.assertEqual((len(examples), summary["by_template"]["DD * DD - DD"], summary["sources"]),
                             (1501, 1, {"T61 corpus": 1500, "fill-in": 1}))
            path.write_text(path.read_text().replace("3960 - 5 = 3955", "3960 - 5 = 3956"))
            with self.assertRaisesRegex(ValueError, "fails the Level-2 filter"):
                fis.load_examples(self.rows, path)
            root = Path(temp)
            with self.assertRaisesRegex(FileNotFoundError, "T61 corpus"):
                fis.parent_corpus(root, T61)
            (root / "configs" / T61).mkdir(parents=True)
            (root / "configs" / T61 / "sft-examples.jsonl").write_bytes(T61_CORPUS.read_bytes())
            self.assertEqual(fis.parent_corpus(root, T61), root / "configs" / T61 / "sft-examples.jsonl")

    def test_adoption_counts_the_new_shape_on_validation(self):
        rows = read_rows(KIT / "validation.csv")
        hard = [r for r in rows if ctf.HARD.fullmatch(r["expression"])]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.jsonl"
            path.write_text("".join(json.dumps({"id": r["id"], "completion": SPLIT if i == 0 else DRAFT,
                                                "finished": True}) + "\n" for i, r in enumerate(hard)))
            self.assertEqual(fis.adoption(rows, path),
                             {"DD * DD - DD": {"questions": 50, "split_shape": 0, "unfinished": 0}})
            path.write_text(json.dumps({"id": "x", "completion": SPLIT}) + "\n"
                            + json.dumps({"id": "y", "completion": DRAFT, "finished": False}) + "\n")
            self.assertEqual(fis.adoption([{"id": "x", "expression": "42 * 95 - 35"},
                                           {"id": "y", "expression": "42 * 95 - 35"}], path),
                             {"DD * DD - DD": {"questions": 2, "split_shape": 1, "unfinished": 1}})

    def test_recipe_and_notebook_match_t61(self):
        self.assertEqual(recipe("T65"), recipe("T61"))
        config = {}
        notebook = json.loads((ARCHIVE / "C_sft-grpo-T65-fromT61.ipynb").read_text())
        exec("".join(notebook["cells"][1]["source"]), {}, config)
        # The notebook now launches the seed-43 replication, paired against T61 and the seed-42 run.
        self.assertEqual(tuple(config[k] for k in ("TASK", "PARENT_TASK", "SEED", "CHANGE", "SOURCE_RUN", "CONTROL_RUN_IDS")),
                         ("T65", "T61", 43, "seed43", T61, [T61, "12-06-06-08_C_sft-grpo-T65-fromT61-split-subtraction"]))


if __name__ == "__main__":
    unittest.main()
