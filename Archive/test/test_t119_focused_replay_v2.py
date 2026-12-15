"""Tests for T119: T115's focused replay continued from T116 seed 43, with unscaled advantages and a distance reward
that gives all-wrong groups a gradient."""

from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import group_recipes as recipes
import group_workflow as workflow

T116_S43 = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43"
T116_GROUPS = REPO / "result/logs" / T116_S43 / "grpo/groups.jsonl"


def score(settings, predictions, gold, train_id="train_0001"):
    groups = recipes.TrainingGroups([{"train_id": train_id, "difficulty": "hard", "expression": "57 * 79 - 22"}],
                                    settings, 42)
    groups.step_arm = recipes.STEP_ARMS["reference"]
    groups.standalone = {}
    completions = [f"FINAL: {p}" if p is not None else "no answer" for p in predictions]
    return groups.score(completions, [[0] * 10] * len(predictions), [str(gold)] * len(predictions),
                        [train_id] * len(predictions), )


class T119FocusedReplayV2(unittest.TestCase):
    def test_recipe_is_t115_with_two_grpo_changes(self):
        settings = recipes.recipe("T119")
        self.assertEqual((settings.scale_rewards, settings.reward), (False, "wrong_group_distance"))
        from dataclasses import replace
        self.assertEqual(replace(settings, scale_rewards=True, reward="starter"), recipes.recipe("T115"))
        self.assertEqual(settings.trainable_count, 964_608)
        self.assertIn("T119", recipes.FOCUSED_REPLAY_TASKS)
        self.assertIn("T119", recipes.REFERENCE_REWARD_TASKS)  # The final-answer reward, extended in all-wrong groups.
        self.assertEqual((recipes.SOURCES["T119"], recipes.PARENTS["T119"]), (("T116",), "T116"))
        self.assertEqual(recipes.controls_for("T119"), ("T116", "T119"))
        self.assertIn("T119", recipes.GROUPS["E"])

    def test_schedule_from_t116_seed43_log(self):
        rows = workflow.read_rows(KIT / "train.csv")
        meta, schedule = workflow.focused_replay_schedule(rows, T116_GROUPS, steps=100, seed=42)
        self.assertEqual(len(schedule), 100)
        self.assertTrue(all(len(batch) == 8 == len(set(batch)) for batch in schedule))
        self.assertLessEqual({key for batch in schedule for key in batch}, {row["id"] for row in rows})
        self.assertGreater(meta["ms_focus"], 0)

    def test_distance_reward_only_in_all_wrong_groups(self):
        settings = recipes.recipe("T119")
        g = settings.group_size
        # All wrong: closer answers earn more, invalid earns 0, all stay below a correct draw's 1.0.
        wrong = [4481 + 100, 4481 - 10, 4481 + 600, None] + [4481 + 100] * (g - 4)
        scores = score(settings, wrong, 4481)
        self.assertAlmostEqual(scores[0], 0.1 * (1 - 100 / 500))
        self.assertAlmostEqual(scores[1], 0.1 * (1 - 10 / 500))
        self.assertEqual((scores[2], scores[3]), (0.0, 0.0))
        self.assertTrue(max(scores) < 0.1)
        # One correct draw: the ordinary final-answer reward (1.0 / 0.1 / 0.0) for the whole group.
        mixed = [4481] + wrong[1:]
        self.assertEqual(score(settings, mixed, 4481)[:4], [1.0, 0.1, 0.1, 0.0])
        # T115's reward is unchanged in an all-wrong group.
        self.assertEqual(set(score(recipes.recipe("T115"), wrong, 4481)), {0.1, 0.0})


if __name__ == "__main__":
    unittest.main()
