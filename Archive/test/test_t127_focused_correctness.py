"""Tests for T127 and T128: T115's focused replay with the 1.0 / 0.0 correctness reward, continued from T124 step-0450
(T127) and from T116 seed 43 step-0450 (T128)."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import group_recipes as recipes
import group_workflow as workflow

T124 = "12-09-10-08_C_sft-grpo-T124-fromT121-unscaled-correctness"
T124_GROUPS = REPO / "result/logs" / T124 / "grpo/groups.jsonl"
T116_S43 = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43"


def score(settings, predictions, gold, train_id="train_0001"):
    groups = recipes.TrainingGroups([{"train_id": train_id, "difficulty": "hard", "expression": "57 * 79 - 22"}],
                                    settings, 42)
    groups.step_arm = recipes.STEP_ARMS["reference"]
    groups.standalone = {}
    completions = [f"FINAL: {p}" if p is not None else "no answer" for p in predictions]
    return groups.score(completions, [[0] * 10] * len(predictions), [str(gold)] * len(predictions),
                        [train_id] * len(predictions))


class T127FocusedCorrectness(unittest.TestCase):
    def test_recipe_is_t115_with_the_correctness_reward(self):
        settings = recipes.recipe("T127")
        self.assertEqual((settings.reward, settings.scale_rewards, settings.steps, settings.lr),
                         ("correctness", True, 100, 1e-5))
        self.assertEqual(replace(settings, reward="starter"), recipes.recipe("T115"))
        self.assertEqual(settings.trainable_count, 964_608)
        self.assertIn("T127", recipes.FOCUSED_REPLAY_TASKS)
        self.assertIn("T127", recipes.REFERENCE_REWARD_TASKS)
        self.assertIn("T127", recipes.SOURCE_REQUIRED)
        self.assertEqual((recipes.SOURCES["T127"], recipes.PARENTS["T127"]), (("T124",), "T124"))
        self.assertEqual(recipes.controls_for("T127"), ("T115", "T124", "T127"))
        self.assertIn("T127", recipes.GROUPS["E"])

    def test_schedule_from_t124_log(self):
        rows = workflow.read_rows(KIT / "train.csv")
        meta, schedule = workflow.focused_replay_schedule(rows, T124_GROUPS, steps=100, seed=42)
        self.assertEqual(len(schedule), 100)
        self.assertTrue(all(len(batch) == 8 == len(set(batch)) for batch in schedule))
        self.assertLessEqual({key for batch in schedule for key in batch}, {row["id"] for row in rows})
        self.assertGreater(meta["ms_focus"], 4)

    def test_reward_is_one_for_right_and_zero_otherwise(self):
        settings = recipes.recipe("T127")
        draws = [4481, 4581, None] + [4481] * (settings.group_size - 3)
        self.assertEqual(score(settings, draws, 4481)[:3], [1.0, 0.0, 0.0])
        # T115's starter reward gives a wrong but parsed answer 0.1.
        self.assertEqual(score(recipes.recipe("T115"), draws, 4481)[:3], [1.0, 0.1, 0.0])


class T128FocusedCorrectnessOnT116(unittest.TestCase):
    def test_recipe_is_t127s_from_t116_seed43(self):
        self.assertEqual(recipes.recipe("T128"), recipes.recipe("T127"))
        self.assertIn("T128", recipes.FOCUSED_REPLAY_TASKS)
        self.assertIn("T128", recipes.REFERENCE_REWARD_TASKS)
        self.assertIn("T128", recipes.SOURCE_REQUIRED)
        self.assertEqual((recipes.SOURCES["T128"], recipes.PARENTS["T128"]), (("T116",), "T116"))
        self.assertEqual(recipes.controls_for("T128"), ("T116", "T119", "T128"))
        self.assertIn("T128", recipes.GROUPS["E"])

    def test_schedule_from_t116_seed43_log(self):
        rows = workflow.read_rows(KIT / "train.csv")
        meta, schedule = workflow.focused_replay_schedule(rows, REPO / "result/logs" / T116_S43 / "grpo/groups.jsonl",
                                                          steps=100, seed=42)
        self.assertEqual(len(schedule), 100)
        self.assertGreater(meta["ms_focus"], 4)


if __name__ == "__main__":
    unittest.main()
