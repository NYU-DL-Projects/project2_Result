"""Exercise the T49 training data filters and checkpoint rule without running a model."""
from hashlib import sha256
import ast
import json
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]
import verbatim_partials as experiment
from group_recipes import TEMPLATES, holdout_ids, training_pool
from group_workflow import read_rows


class VerbatimPartials(unittest.TestCase):
    def test_wiring_and_supplied_final_label(self):
        row = {"expression": "17 * 23 - 12", "answer": "379"}
        instruction = experiment.skeleton(row["expression"], "right")
        self.assertIn("17 * 20 = ___", instruction)
        self.assertIn("17 * 3 = ___", instruction)
        self.assertNotIn("379", instruction)
        trace = "17 * 20 = 5\n17 * 3 = 8\n5 + 8 = 4\n4 - 12 = 379\nFINAL: 379"
        self.assertTrue(experiment.accepted(row, trace))
        self.assertFalse(experiment.accepted(row, trace.replace("5 + 8", "5 + 9")))
        self.assertFalse(experiment.accepted(row, trace.replace("FINAL: 379", "FINAL: 378")))

    def test_holdout_checkpoint_selection(self):
        def metric(overall, hard):
            return {"all": {"correct": overall}, "templates": {TEMPLATES[-1]: {"correct": hard}}}
        m = {"100": metric(284, 39), "200": metric(284, 40), "300": metric(284, 40)}
        self.assertEqual(experiment.select_checkpoint(m), 200)
        m["100"] = metric(285, 39)
        self.assertEqual(experiment.select_checkpoint(m), 100)

    def test_archive_rows_and_launcher_hashes(self):
        rows = read_rows(KIT / "train.csv")
        eligible = set(training_pool(rows, experiment.SETTINGS.prompt))
        self.assertTrue(eligible.isdisjoint(holdout_ids(rows)))
        archive = ARCHIVE.parent / "result/logs" / experiment.T35 / "grpo/groups.jsonl"
        self.assertEqual(sha256(archive.read_bytes()).hexdigest(), experiment.T35_DRAWS)
        with archive.open() as stream:
            examples = experiment.nonhard_examples([r for r in rows if r["id"] in eligible],
                                                    (json.loads(line) for line in stream))
        self.assertEqual(len({e["id"] for e in examples}), 800)
        lookup = {r["id"]: r for r in rows}
        self.assertTrue(all(experiment.accepted(lookup[e["id"]], e["completion"]) for e in examples))
        n = json.loads((ARCHIVE / "outdate/C/C_sft-grpo-T49-fromT48-verbatim.ipynb").read_text())
        setup = ast.parse("".join(n["cells"][3]["source"]))
        hashes = next(ast.literal_eval(x.value) for x in setup.body if isinstance(x, ast.Assign)
                      and getattr(x.targets[0], "id", "") == "TOOL_HASHES")
        historical = {"group_model.py": "1c977f3ab9ec1c4407bd8cebfb6192069e4464d572e99e5d00144bc275f56f41",
                      'group_recipes.py': '33755ce44797ad01d2f021ac53926f9926dc6750fe853c20712d1be27b99f6be', 'group_workflow.py': '3612a4966c8235d88e8bf4b6907a9a111efb15de5b5f62f7a55eb3ab1ae063e5',
                      'clean_trace_filter.py': '7fad36aea24f31cbce156fab7ab720389ed1499ae6bc1c29430d904ad54f5561'}
        for filename, digest in hashes.items():
            self.assertEqual(historical.get(filename, sha256((ARCHIVE / "tools" / filename).read_bytes()).hexdigest()), digest)
