"""Check the T60/T61 Level-2 rebuild of the T40 -> T47 lineage against the archived runs, without a model."""

import ast
import inspect
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
RESULT = REPO / "result"
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import clean_lineage as cl
import clean_trace_filter as ctf
from group_recipes import recipe, template_of
from group_workflow import read_rows, trace_sft_examples
import partial_product_traces as ppt

T40 = "12-04-12-42_C_sft-grpo-T40-fromT39-partials"
T60 = "12-05-23-28_C_sft-grpo-T60-fromT36-clean-partials"
UNIFORM = "12-04-10-15_C_sft-grpo-T38-fromT36-uniform"
# A fixture for the one hard question Q11 never sampled. T36 never produced one in the T60 collection.
TRAIN_0565 = "22 * 90 = 1980\n22 * 2 = 44\n1980 + 44 = 2024\n2024 - 40 = 1984\nFINAL: 1984"


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class CleanLineage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")
        cls.selection, cls.audit = trace_sft_examples(cls.rows, cl.t36_groups(RESULT), "uniform", 42, arithmetic=False)
        cls.hard = cl.hard_rows(cls.rows, cls.selection)
        cls.partials, cls.draws = cl.replay_partials(RESULT, cls.hard)

    def test_module_computes_no_intermediate_values(self):
        tree = ast.parse(inspect.getsource(cl))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Sub, ast.FloorDiv, ast.Mod)):
                self.fail(f"Arithmetic operator {type(node.op).__name__} at line {node.lineno}")
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertNotIn("partial_product_traces", imported)  # Its Level-3 checks never reach a T60/T61 run.
        self.assertEqual((cl.T36_RUN, cl.T36_SHA256), (ppt.TEACHER, ppt.TEACHER_HASH))

    def test_t39_selection_without_arithmetic_differs_only_where_the_check_decided(self):
        original = jsonl(RESULT / "configs" / UNIFORM / "sft-examples.jsonl")
        checked, _ = trace_sft_examples(self.rows, cl.t36_groups(RESULT), "uniform", 42)
        self.assertEqual(checked, original)  # The default still reproduces T39 exactly.
        before = {e["id"]: e["completion"] for e in original}
        after = {e["id"]: e["completion"] for e in self.selection}
        self.assertEqual(len(after), 480)
        self.assertEqual(sum(after.get(i) == text for i, text in before.items()), 478)
        self.assertEqual((sorted(set(after) - set(before)), sorted(set(before) - set(after))),
                         (["train_0565"], ["train_1397"]))
        # The newly admitted traces carry offsetting mistakes that only the arithmetic check rejected.
        self.assertEqual(after["train_0565"], "22 * 92 = 2044\n2044 - 40 = 1984\nFINAL: 1984")
        self.assertEqual(after["train_1311"], "68 * 73 = 4954\n4954 - 66 = 4898\nFINAL: 4898")

    def test_q11_replay_matches_its_arithmetic_selection(self):
        self.assertEqual(len(self.hard), 68)
        self.assertEqual(self.draws, 3120)
        q11 = json.loads((RESULT / "evaluations/train" / cl.Q11_RUN / "units-first/verified.json").read_text())
        self.assertEqual(self.partials, q11)
        self.assertEqual(sorted(set(self.hard) - set(self.partials)), ["train_0565"])

    def test_t60_corpus_drops_uncovered_hard_questions_and_otherwise_keeps_t40_traces(self):
        without = cl.t60_corpus(self.rows, self.selection, self.partials)
        self.assertEqual([e["id"] for e in without], [e["id"] for e in self.selection if e["id"] != "train_0565"])
        self.assertEqual(sum(template_of(e["expression"]) == "DD * DD - DD" for e in without), 67)
        corpus = cl.t60_corpus(self.rows, self.selection, {**self.partials, "train_0565": TRAIN_0565})
        self.assertEqual([e["id"] for e in corpus], [e["id"] for e in self.selection])
        t40 = {e["id"]: e["completion"] for e in jsonl(RESULT / "configs" / T40 / "sft-examples.jsonl")}
        mine = {e["id"]: e["completion"] for e in corpus}
        self.assertEqual(sum(mine[i] == t40[i] for i in set(mine) & set(t40)), 479)
        self.assertEqual(sum(template_of(e["expression"]) == "DD * DD - DD" for e in corpus), 68)
        self.assertTrue(all(ctf.format_only_working(r, mine[r["id"]]) for r in self.rows if r["id"] in mine))
        with self.assertRaisesRegex(ValueError, "fails the Level-2 filter"):
            cl.t60_corpus(self.rows, self.selection, {**self.partials, "train_0565": TRAIN_0565.replace("1984", "1985")})

    def test_collection_prompts_show_only_surface_digits(self):
        modes = [mode for mode, _ in cl.SCHEDULE]
        self.assertEqual((modes[:4], len(modes)), (["generic", "operand-hint", "operand-hint", "operand-hint"], 52))
        self.assertEqual(len(set(seed for _, seed in cl.SCHEDULE)), 52)
        for row in self.rows:
            if not ctf.HARD.fullmatch(row["expression"]):
                continue
            operands = re.findall(r"\d+", row["expression"])
            allowed = {*operands, *(part for x in operands for part in (x[0] + "0", x[1]))}
            for mode in set(modes):
                with self.subTest(row["id"], mode=mode):
                    prompt = cl.instruction(row["expression"], mode)
                    self.assertEqual(prompt, ppt.instruction(row["expression"], mode))  # Q11's exact text.
                    self.assertLessEqual(set(re.findall(r"\d+", prompt)), allowed)

    def test_t61_reads_only_t60_and_t35_and_tops_up_the_rest(self):
        fake = T60
        run, rollouts, holdouts = cl.t61_sources(RESULT, fake)
        self.assertEqual((run, [label for label, _ in rollouts], holdouts),
                         (fake, [f"{fake}/grpo"], (fake, ctf.T35_REF_RUN, ctf.T35_BIN_RUN)))
        with TemporaryDirectory() as temp:
            # Only T60's outputs and the two T35 holdouts are linked in; T61 must not read any other archived run.
            root = Path(temp)
            for folder, source in ((root / "configs" / fake, RESULT / "configs" / fake),
                                   (root / "logs" / fake, RESULT / "logs" / fake),
                                   (root / "evaluations/holdout" / fake, RESULT / "evaluations/holdout" / fake)):
                folder.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(source, folder)
            for name in (ctf.T35_REF_RUN, ctf.T35_BIN_RUN):
                os.symlink(RESULT / "evaluations/holdout" / name, root / "evaluations/holdout" / name)
            corpus = cl.t61_corpus(root, self.rows, fake)
            for name in (ctf.T35_BIN_RUN, fake):  # Every source must exist; none may be silently replaced by top-up.
                (root / "evaluations/holdout" / name).rename(root / "evaluations/holdout" / f"{name}.off")
                with self.assertRaisesRegex(FileNotFoundError, name):
                    cl.t61_corpus(root, self.rows, fake)
                (root / "evaluations/holdout" / f"{name}.off").rename(root / "evaluations/holdout" / name)
            self.assertEqual(len(corpus), 1770)
            self.assertEqual(sum(template_of(e["expression"]) == "DD * DD - DD" for e in corpus), 271)
            self.assertTrue(all(e["source_run"].startswith((fake, ctf.T35_REF_RUN, ctf.T35_BIN_RUN)) for e in corpus))
            missing = cl.uncovered(self.rows, corpus)
            self.assertEqual(len(missing), 30)
            # T47 covered 22 of them, 20 hard, from T45's rollouts. Those texts serve as top-up draws here.
            t47 = {e["id"]: e["completion"] for e in jsonl(RESULT / "manifests" / ctf.T47_CORPUS_FILENAME)}
            a, b = [key for key in missing if key in t47][:2]
            draws = root / "completions.jsonl"
            draws.write_text("".join(json.dumps({"id": key, "completion": text, "finished": finished}) + "\n"
                                     for key, text, finished in ((a, "garbled", True), (a, t47[a], True),
                                                                 (b, t47[b], False))))
            topped = cl.top_up(self.rows, corpus, draws, "T61/top-up")
            self.assertEqual(len(topped), 1771)
            self.assertEqual([e for e in topped if e["source_run"] == "T61/top-up"],
                             [{"id": a, "expression": t47_row["expression"], "completion": t47[a],
                               "source_run": "T61/top-up"} for t47_row in self.rows if t47_row["id"] == a])
            self.assertEqual(topped, sorted(topped, key=lambda e: ctf.trace_rank(42, "t47-clean-order", e["id"])))
            draws.write_text(json.dumps({"id": corpus[0]["id"], "completion": "", "finished": True}) + "\n")
            with self.assertRaisesRegex(ValueError, "covered or unknown"):
                cl.top_up(self.rows, corpus, draws, "T61/top-up")

    def test_recipes_match_the_runs_they_rebuild(self):
        self.assertEqual((recipe("T60"), recipe("T61")), (recipe("T40"), recipe("T47")))
        self.assertEqual(cl.TOP_UP_DRAWS, 64)
        for name, expected in (("outdate/C/C_sft-grpo-T60-fromT36.ipynb", ("T60", "T36", "clean-partials", cl.T36_RUN,
                                                                  [T40])),
                               ("C_sft-grpo-T61-fromT60.ipynb", ("T61", "T60", "clean-lineage", T60,
                                                                  ["12-04-23-25_C_sft-grpo-T47-fromT45-clean-full1800"]))):
            config = {}
            exec("".join(json.loads((ARCHIVE / name).read_text())["cells"][1]["source"]), {}, config)
            self.assertEqual(tuple(config[k] for k in ("TASK", "PARENT_TASK", "CHANGE", "SOURCE_RUN", "CONTROL_RUN_IDS")),
                             expected)


if __name__ == "__main__":
    unittest.main()
