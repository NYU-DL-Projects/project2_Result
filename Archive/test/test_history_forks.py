from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a / "tools"), str(a / "project2_starterkit")]
from group_recipes import template_of, TEMPLATES
from group_workflow import read_rows
from history_forks_grpo import PLAN, screen_panel
from linked_outcome import linked_outcomes
from mixed_panel_grpo import training_panel
from training_history_panel import SOURCE_LOGS, MIXED_EXPRESSIONS


class HistoryPanelTests(unittest.TestCase):
    def test_uses_only_published_training_completions_and_labels(self):
        labels = {r["expression"]: int(r["answer"]) for r in read_rows(a / "project2_starterkit/train.csv")}
        mixed = set()
        for name, digest in SOURCE_LOGS.items():
            raw = (a.parent / "result/logs" / name).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), digest)
            for row in map(json.loads, raw.splitlines()):
                question = row["expression"]
                if any(linked_outcomes(question, row["texts"], labels[question])):
                    mixed.add(question)
        self.assertEqual(len(mixed), 41)
        self.assertEqual(mixed, set(MIXED_EXPRESSIONS))

    def test_matched_counts_holdout_exclusion_and_frozen_screen(self):
        kit = a / "project2_starterkit"
        reference = a.parent / "result/logs" / PLAN["retention_run"] / "frozen-screen.jsonl"
        held = [json.loads(line)["expression"] for line in reference.read_bytes().splitlines()]
        rows, holdout = training_panel(kit, PLAN["counts"], PLAN["panel_seed"], held,
                                       hard_priority=MIXED_EXPRESSIONS, priority_count=32)
        questions = [r["expression"] for r in rows]
        self.assertEqual(len(set(questions)), 120)
        self.assertFalse(set(questions).intersection(held + [q["expression"] for q in holdout]))
        self.assertEqual(sum(q in MIXED_EXPRESSIONS for q in questions), 32)
        eligible = [r for r in rows if template_of(r["expression"]) == TEMPLATES[-1]
                    and not r["expression"].split()[2].endswith("0")]
        sample = screen_panel(eligible)
        self.assertEqual(len({r["expression"] for r in sample}), 48)
        self.assertEqual(sum(r["expression"] in MIXED_EXPRESSIONS for r in sample), 24)


if __name__ == "__main__":
    unittest.main()
