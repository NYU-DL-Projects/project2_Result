"""Tests for T54 focused GRPO replay continuation from T47 step-0450."""

import json
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
KIT = ARCHIVE / "project2_starterkit"
sys.path.insert(0, str(ARCHIVE / "tools"))
sys.path.insert(0, str(KIT))

import group_recipes as recipes
import group_workflow as workflow


T47_RUN = "12-04-23-25_C_sft-grpo-T47-fromT45-clean-full1800"
T47_GROUPS = REPO / "result/logs" / T47_RUN / "grpo/groups.jsonl"


class T54FocusedReplayTests(unittest.TestCase):
    def test_recipe_budget_and_reference_reward_alignment(self):
        settings = recipes.recipe("T54")
        self.assertEqual(settings.trainable_count, 964_608)
        self.assertLessEqual(settings.trainable_count, 1_000_000)
        self.assertEqual(settings.rank, 1)
        self.assertEqual(settings.mlp_rank, 2)
        self.assertEqual(settings.alpha, 32)
        self.assertEqual(settings.group_size, 16)
        self.assertEqual(settings.microbatch, 16)
        self.assertEqual(settings.accumulation, 8)
        self.assertEqual(settings.steps, 100)
        self.assertEqual(settings.passes, 0)
        self.assertAlmostEqual(settings.lr, 1e-5)
        self.assertEqual(settings.prompt, "one_step_per_line")
        self.assertEqual(settings.pool, "full_all")
        self.assertEqual(settings.save_every, 25)
        self.assertIn("T54", recipes.REFERENCE_REWARD_TASKS)
        self.assertIn("T54", recipes.SOURCE_REQUIRED)
        self.assertEqual(recipes.SOURCES["T54"], ("T47",))
        self.assertEqual(recipes.PARENTS["T54"], "T47")
        self.assertEqual(recipes.controls_for("T54"), ("T47",))
        self.assertEqual(recipes.DESCRIPTIONS["T54"], "focused-replay")

    def test_focused_replay_schedule_uses_only_train_ids_and_matches_slot_mix(self):
        train_rows = workflow.read_rows(KIT / "train.csv")
        by_id = {r["id"]: r for r in train_rows}
        meta, schedule = workflow.focused_replay_schedule(train_rows, T47_GROUPS, steps=100, seed=42)
        meta2, schedule2 = workflow.focused_replay_schedule(train_rows, T47_GROUPS, steps=100, seed=42)
        self.assertEqual(meta, meta2)
        self.assertEqual(schedule, schedule2)
        self.assertEqual(len(schedule), 100)
        self.assertEqual(meta["ms_focus"], 118)
        self.assertEqual(meta["ms_focus_pass2"], 55)
        self.assertEqual(meta["ms_anchor"], 182)
        self.assertEqual(meta["other_focus"], 39)
        self.assertEqual(meta["other_focus_pass2"], 18)
        self.assertEqual(meta["other_anchor"], 1461)

        # Verify every batch has 8 unique train.csv IDs and exact 6 DD*DD-DD + 2 other5 composition.
        groups = [json.loads(line) for line in T47_GROUPS.read_text().splitlines() if line.strip()]
        any_err = {
            g["train_id"]
            for g in groups
            if g["correct"] < (len(g["draws"]) if isinstance(g["draws"], list) else int(g["draws"]))
        }
        seen = set()
        for batch in schedule:
            self.assertEqual(len(batch), 8)
            self.assertEqual(len(set(batch)), 8)
            self.assertTrue(set(batch) <= by_id.keys())
            ms_f = sum(recipes.template_of(by_id[i]["expression"]) == "DD * DD - DD" and i in any_err for i in batch)
            ms_a = sum(recipes.template_of(by_id[i]["expression"]) == "DD * DD - DD" and i not in any_err for i in batch)
            ot_f = sum(recipes.template_of(by_id[i]["expression"]) != "DD * DD - DD" and i in any_err for i in batch)
            ot_a = sum(recipes.template_of(by_id[i]["expression"]) != "DD * DD - DD" and i not in any_err for i in batch)
            self.assertEqual((ms_f, ms_a, ot_f, ot_a), (4, 2, 1, 1))
            seen.update(batch)

        # All 118 DD*DD-DD focus IDs and all 39 other-template focus IDs must be covered.
        ms_focus_all = {i for i in any_err if recipes.template_of(by_id[i]["expression"]) == "DD * DD - DD"}
        ot_focus_all = {i for i in any_err if recipes.template_of(by_id[i]["expression"]) != "DD * DD - DD"}
        self.assertTrue(ms_focus_all <= seen)
        self.assertTrue(ot_focus_all <= seen)

    def test_worker_cli_accepts_t54_continuation_adapter(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import group_model as model_worker

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "checkpoints/parent/adapter"
            adapter.mkdir(parents=True)
            pool = root / "configs/run/pool.json"
            pool.parent.mkdir(parents=True)
            pool.write_text("[]")
            called = []
            argv = [
                "group_model.py", "grpo", "--kit", str(KIT), "--task", "T54", "--seed", "42",
                "--output", str(root / "checkpoints/run/grpo"),
                "--logs", str(root / "logs/run/grpo"),
                "--step-arm", "reference", "--pool", str(pool), "--adapter", str(adapter),
            ]
            with patch.object(model_worker, "drive_results", return_value=root), \
                 patch.object(model_worker, "train", side_effect=lambda a: called.append(a)), \
                 patch.object(sys, "argv", argv):
                model_worker.main()
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0].task, "T54")
            self.assertEqual(called[0].adapter, adapter)


if __name__ == "__main__":
    unittest.main()
