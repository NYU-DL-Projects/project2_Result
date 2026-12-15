"""Checks for training-label-only rewards and matched prompt selection."""
import csv
import sys
import unittest
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from group_recipes import first_operation, initial_equation, shaped_group, step_pool


class RewardTests(unittest.TestCase):
    def test_worker_accepts_saved_adapter_for_reward_comparisons(self):
        import tempfile
        from unittest.mock import patch
        import group_model
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task, arm in (("T30", "exact"), ("T31", "prefix-four"), ("T32", "units-digit"),
                              ("T41", "reference"), ("T42", "reference")):
                argv = ["worker", "grpo", "--kit", str(ARCHIVE / "project2_starterkit"),
                        "--output", str(root / "checkpoints/out/adapter"), "--logs", str(root / "logs/out"),
                        "--adapter", str(root / "checkpoints/source/sft-adapter"), "--task", task, "--step-arm", arm]
                with patch.object(sys, "argv", argv), patch.object(group_model, "drive_results", return_value=root), patch.object(group_model, "train") as train:
                    group_model.main()
                    self.assertEqual(train.call_args.args[0].step_arm, arm)

    def test_supplied_overlap_and_pool(self):
        with (ARCHIVE / "project2_starterkit/train.csv").open() as f:
            rows = list(csv.DictReader(f))
        pool, labels = step_pool(rows, 42)
        pilot, _ = step_pool(rows, 42, pilot=True)
        matched = {r["id"] for r in rows if first_operation(r["expression"]) in labels}
        self.assertEqual((len(pool), len(pilot), len(matched)), (150, 60, 29))
        self.assertTrue(matched <= pool and matched <= pilot)

    def test_order_grounding(self):
        self.assertEqual(initial_equation("54 + 5 * 9", "9 × 5 = 40\nFINAL: 94")[1], 40)
        self.assertIsNone(initial_equation("54 + 5 * 9", "54 + 5 = 59\nFINAL: 94"))
        self.assertIsNone(initial_equation("(25 - 18) * 5", "18 - 25 = -7"))
        self.assertIsNone(initial_equation("54 + 5 * 9", "FINAL: 99\n5 * 9 = 45"))

    def test_reward_order_and_lookups(self):
        texts = ["FINAL: 35", "25 - 18 = 7\nFINAL: 34", "25 - 18 = 8\nFINAL: 34", "FINAL: 34", "35"]
        def score(arm, labels, samples=None):
            return shaped_group(arm, "(25 - 18) * 5", 35, texts, labels, samples)[0]
        self.assertEqual(score("provided", {"25 - 18": 7}), [1.0, .30, .15, .10, 0])
        self.assertEqual(score("provided", {}), [1.0, .15, .15, .10, 0])
        self.assertEqual(score("prefix", {}, lambda p: ["FINAL: 35"] * 2 + ["FINAL: 34"] * 2),
                         [1.0, .2, .2, .1, 0])
        self.assertEqual(score("units", {}), [1.0, .1, .1, .1, 0])
        result, _ = shaped_group("units", "54 + 5 * 9", 99, ["FINAL: 39", "FINAL: -39", "FINAL: 92"], {})
        self.assertEqual(result, [.15, .1, .1])
