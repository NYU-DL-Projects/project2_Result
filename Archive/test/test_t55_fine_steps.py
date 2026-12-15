"""Check the T55 trace shape, its Level-2 collection prompts and the SFT corpus assembly without a model."""

import ast
import inspect
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import fine_steps as fs
from group_recipes import TEMPLATES, recipe, template_of
from group_workflow import read_rows

PARENT = REPO / "result/manifests/t47_clean_full1800_partials.jsonl"
HARD = "57 * 70 = 3500 + 490 = 3990\n57 * 9 = 450 + 63 = 513\n3990 + 513 = 4503\n4503 - 22 = 4400 + 103 - 22 = 4400 + 81 = 4481\nFINAL: 4481"


class FineSteps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")
        cls.parent = fs.load_parent(PARENT)

    def test_module_computes_no_intermediate_values(self):
        tree = ast.parse(inspect.getsource(fs))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Sub, ast.FloorDiv, ast.Mod)):
                self.fail(f"Arithmetic operator {type(node.op).__name__} at line {node.lineno}")

    def test_shape_and_supplied_answer(self):
        hard = {"expression": "57 * 79 - 22", "answer": "4481"}
        self.assertTrue(fs.accepted(hard, HARD))
        self.assertTrue(fs.accepted(hard, HARD.replace("57 * 70 = 3500 + 490 = 3990\n57 * 9 = 450 + 63 = 513",
                                                       "79 * 50 = 3500 + 450 = 3950\n79 * 7 = 490 + 63 = 553")
                                     .replace("3990 + 513", "3950 + 553")))
        no_borrow = {"expression": "42 * 95 - 35", "answer": "3955"}
        self.assertTrue(fs.accepted(no_borrow, "42 * 90 = 3600 + 180 = 3780\n42 * 5 = 200 + 10 = 210\n"
                                               "3780 + 210 = 3990\n3990 - 35 = 3900 + 90 - 35 = 3900 + 55 = 3955\nFINAL: 3955"))
        rejected = {
            "wrong final answer": HARD.replace("4481", "4381"),
            "T47 shape": "57 * 70 = 3990\n57 * 9 = 513\n3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481",
            "unsplit product": HARD.replace("57 * 9 = 450 + 63 = 513", "57 * 9 = 513"),
            "missing place-value zero": HARD.replace("3500 + 490", "350 + 490"),
            "sum not copied": HARD.replace("3990 + 513 = 4503", "3990 + 512 = 4503"),
            "last two digits not copied": HARD.replace("4400 + 103 - 22", "4400 + 102 - 22"),
            "hundreds not copied": HARD.replace("= 4400 + 81", "= 4300 + 81"),
            "borrow without moving 100": HARD.replace("4400 + 103 - 22", "4500 + 3 - 22"),
            "plain subtraction": HARD.replace("4503 - 22 = 4400 + 103 - 22 = 4400 + 81 = 4481", "4503 - 22 = 4481"),
            "trailing text": HARD + "\nDone",
        }
        for name, text in rejected.items():
            with self.subTest(name):
                self.assertFalse(fs.accepted(hard, text))
        cases = [({"expression": "79 * 9", "answer": "711"}, "79 * 9 = 630 + 81 = 711\nFINAL: 711", True),
                 ({"expression": "79 * 9", "answer": "711"}, "79 * 9 = 711\nFINAL: 711", False),
                 ({"expression": "40 * 9", "answer": "360"}, "40 * 9 = 360\nFINAL: 360", True),
                 ({"expression": "47 * 1", "answer": "47"}, "47 * 1 = 40 + 7 = 47\nFINAL: 47", False),
                 ({"expression": "(43 - 17) * 6", "answer": "156"}, "43 - 17 = 26\n26 * 6 = 120 + 36 = 156\nFINAL: 156", True),
                 ({"expression": "(43 - 37) * 6", "answer": "36"}, "43 - 37 = 6\n6 * 6 = 36\nFINAL: 36", True),
                 ({"expression": "(43 - 37) * 6", "answer": "36"}, "43 - 37 = 6\n6 * 6 = 0 + 36 = 36\nFINAL: 36", False),
                 ({"expression": "47 * 70 - 90", "answer": "3200"},
                  "47 * 70 = 2800 + 490 = 3290\n47 * 0 = 0\n3290 + 0 = 3290\n3290 - 90 = 3200 + 90 - 90 = 3200 + 0 = 3200\nFINAL: 3200", True),
                 ({"expression": "12 * 13 - 78", "answer": "78"},
                  "12 * 10 = 120\n12 * 3 = 30 + 6 = 36\n120 + 36 = 156\n156 - 78 = 0 + 156 - 78 = 0 + 78 = 78\nFINAL: 78", True)]
        for row, text, expected in cases:
            with self.subTest(row["expression"], text=text):
                self.assertEqual(fs.accepted(row, text), expected)
        self.assertFalse(fs.fine_shape("57 * 79 - 22", HARD.replace("FINAL: 4481", "FINAL: 4480")))

    def test_skeletons_show_only_surface_digit_splits(self):
        for row in self.rows:
            expression = row["expression"]
            if template_of(expression) not in fs.FINE_TEMPLATES:
                continue
            operands = re.findall(r"\d+", expression)
            allowed = {"0", "1", "2", "3", "4", "100", *operands}
            allowed |= {part for x in operands if len(x) == 2 for part in (x[0] + "0", x[1])}
            for mode in ("second", "first"):
                prompt = fs.skeleton(expression, mode)
                with self.subTest(row["id"], mode=mode):
                    self.assertLessEqual(set(re.findall(r"\d+", prompt)), allowed)
                    self.assertTrue(prompt.endswith("FINAL: ___"))
                    if row["answer"] not in allowed:
                        self.assertNotIn(row["answer"], re.findall(r"\d+", prompt))
        self.assertIn("57 * 70 = ___ + ___ = ___\n57 * 9 = ___ + ___ = ___", fs.skeleton("57 * 79 - 22"))
        self.assertIn("50 * 70, then 7 * 70", fs.skeleton("57 * 79 - 22"))
        self.assertIn("79 * 50 = ___ + ___ = ___\n79 * 7 = ___ + ___ = ___", fs.skeleton("57 * 79 - 22", "first"))
        with self.assertRaises(ValueError):
            fs.skeleton("47 + 38")

    def test_parent_traces_and_collection_targets(self):
        self.assertEqual(len(self.parent), 1792)
        pending = fs.pending_ids(self.rows, self.parent)
        by_template = {t: sum(template_of(r["expression"]) == t for r in self.rows if r["id"] in set(pending))
                       for t in fs.FINE_TEMPLATES}
        self.assertEqual(by_template, {"DD * D": 258, "(DD - DD) * D": 205, "DD * DD - DD": 300})
        examples = fs.build_corpus(self.rows, self.parent, {}, 42)
        summary = fs.coverage(self.rows, examples)
        self.assertFalse(summary["gate_passed"])
        self.assertEqual({t: summary["by_template"][t]["examples"] for t in TEMPLATES},
                         {"DD + DD": 300, "DD - DD": 300, "DD * D": 42, "DD + D * D": 300,
                          "(DD - DD) * D": 95, "DD * DD - DD": 0})
        unchanged = [e for e in examples if template_of(e["expression"]) not in fs.FINE_TEMPLATES]
        self.assertTrue(all(e["completion"] == self.parent[e["id"]] for e in unchanged))

    def test_corpus_prefers_fitting_parent_traces_and_rechecks_every_example(self):
        rows = [{"id": "train_a", "expression": "57 * 79 - 22", "answer": "4481", "difficulty": "hard"},
                {"id": "train_b", "expression": "40 * 9", "answer": "360", "difficulty": "medium"},
                {"id": "train_c", "expression": "79 * 9", "answer": "711", "difficulty": "medium"}]
        parent = {"train_b": "40 * 9 = 360\nFINAL: 360", "train_c": "79 * 9 = 711\nFINAL: 711"}
        found = {"train_a": {"completion": HARD, "round": 2, "mode": "first"},
                 "train_b": {"completion": "40 * 9 = 360\nFINAL: 360", "round": 1, "mode": "second"}}
        examples = fs.build_corpus(rows, parent, found, 42)
        self.assertEqual({e["id"]: e["source"] for e in examples},
                         {"train_a": "collection round 2 (first)", "train_b": "T47 corpus"})
        self.assertEqual(examples, fs.build_corpus(list(reversed(rows)), parent, found, 42))
        with TemporaryDirectory() as temp:
            path = Path(temp) / fs.CORPUS_FILE
            path.write_text("".join(json.dumps(e) + "\n" for e in examples))
            loaded, summary = fs.load_examples(rows, path)
            self.assertEqual(loaded, examples)
            self.assertEqual(summary["sources"], {"collection": 1, "T47 corpus": 1})
            path.write_text("".join(json.dumps({**e, "completion": e["completion"].replace("4481", "4482")}) + "\n"
                                    for e in examples))
            with self.assertRaisesRegex(ValueError, "fails the Level-2 filter"):
                fs.load_examples(rows, path)
            traces = Path(temp) / "predictions.jsonl"
            traces.write_text("".join(json.dumps({"id": r["id"], "completion": c, "finished": f}) + "\n" for r, c, f in
                                      ((rows[0], HARD, True), (rows[2], "79 * 9 = 711\nFINAL: 711", False))))
            self.assertEqual(fs.adoption(rows, traces), {
                "DD * D": {"questions": 1, "fine_shape": 0, "unfinished": 1},
                "(DD - DD) * D": {"questions": 0, "fine_shape": 0, "unfinished": 0},
                "DD * DD - DD": {"questions": 1, "fine_shape": 1, "unfinished": 0}})
            wrong = Path(temp) / "parent.jsonl"
            wrong.write_text(PARENT.read_text().replace("FINAL: 136", "FINAL: 137", 1))
            with self.assertRaisesRegex(ValueError, "archived T47 corpus"):
                fs.load_parent(wrong)

    def test_recipe_matches_t47_and_fits_the_token_cap(self):
        self.assertEqual(recipe("T55"), recipe("T47"))
        notebook = json.loads((ARCHIVE / "outdate/C/C_sft-grpo-T55-fromT47.ipynb").read_text())
        config = {}
        exec("".join(notebook["cells"][1]["source"]), {}, config)
        self.assertEqual((config["SOURCE_RUN"], config["CONTROL_RUN_IDS"], config["CHANGE"], config["PARAMETERS"]),
                         ("12-04-23-25_C_sft-grpo-T47-fromT45-clean-full1800",
                          ["12-04-23-25_C_sft-grpo-T47-fromT45-clean-full1800"], "fine-steps", {}))
        self.assertEqual((fs.COVERAGE_GATE, fs.SFT_GATE), (150, 285))
        self.assertEqual(sorted({samples for _, samples, _ in fs.ROUNDS}), sorted(fs.PROMPTS_PER_CALL))


if __name__ == "__main__":
    unittest.main()
