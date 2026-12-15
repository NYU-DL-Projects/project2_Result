"""Check T124: T121's GRPO from T121's own saved SFT adapter, with unscaled advantages and the 1.0 / 0.0 reward."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import group_recipes as recipes


def score(task, predictions, gold=801):
    """Score one group of the reference arm and return (scores, the group's record)."""
    settings = recipes.recipe(task)
    groups = recipes.TrainingGroups([{"train_id": "train_1636", "difficulty": "medium", "expression": "89 * 9"}],
                                    settings, 42)
    groups.step_arm = recipes.STEP_ARMS["reference"]
    groups.standalone = {}
    completions = [f"FINAL: {p}" if p is not None else "no answer" for p in predictions]
    scores = groups.score(completions, [[0] * 10] * len(predictions), [str(gold)] * len(predictions),
                          ["train_1636"] * len(predictions))
    return scores, groups.records[-1]


class UnscaledCorrectness(unittest.TestCase):
    def test_recipe_is_t121_with_two_grpo_changes(self):
        settings = recipes.recipe("T124")
        self.assertEqual((settings.scale_rewards, settings.reward), (False, "correctness"))
        self.assertEqual(replace(settings, scale_rewards=True, reward="starter"), recipes.recipe("T121"))
        self.assertEqual(settings.lr, recipes.recipe("T121").lr)
        self.assertEqual((recipes.SOURCES["T124"], recipes.PARENTS["T124"]), (("T121",), "T121"))
        self.assertIn("T124", recipes.SFT_CONTINUATIONS)
        self.assertNotIn("T124", recipes.FRESH_FROM_SOURCE)  # No new SFT: T121's saved SFT adapter is the start.
        self.assertNotIn("T124", recipes.WARM_STARTS)
        self.assertIn("T124", recipes.REFERENCE_REWARD_TASKS)
        self.assertEqual(recipes.controls_for("T124"), ("T121", "T124"))

    def test_an_all_wrong_group_with_an_unparsed_draw_no_longer_rewards_its_wrong_answers(self):
        group = recipes.recipe("T124").group_size
        draws = [781] * (group - 1) + [None]  # T121 step 180: 15 parsed wrong answers and 1 unparsed.
        scores, record = score("T124", draws)
        self.assertEqual(scores, [0.0] * group)
        self.assertFalse(record["mixed_reward"])
        old, old_record = score("T121", draws)  # The reference reward: 0.1 for parsed wrong answers.
        self.assertEqual(old, [0.1] * (group - 1) + [0.0])
        self.assertTrue(old_record["mixed_reward"])

    def test_correct_draws_score_1_and_draw_records_match_the_returned_reward(self):
        group = recipes.recipe("T124").group_size
        draws = [801, 781, None] + [801] * (group - 3)
        scores, record = score("T124", draws)
        self.assertEqual(scores[:3], [1.0, 0.0, 0.0])
        self.assertEqual([d["reward"] for d in record["draws"]], scores)
        # The same holds for T119's distance reward, which used to leave the base 0.1 in the record.
        wrong = [781, 700, None] + [781] * (group - 3)
        scores, record = score("T119", wrong)
        self.assertEqual([d["reward"] for d in record["draws"]], scores)
        self.assertAlmostEqual(scores[0], 0.1 * (1 - 20 / 500))

    def test_the_grpo_worker_accepts_the_saved_sft_adapter(self):
        """The worker's own start check (12-09: T124's first run stopped here; the workflow test fakes the worker)."""
        import group_model
        self.assertIsNone(group_model.grpo_start_error("grpo", "T124", "checkpoints/T121/sft-adapter"))
        self.assertEqual(group_model.grpo_start_error("grpo", "T124", None), "T124 GRPO starts from its saved adapter")
        self.assertEqual(group_model.grpo_start_error("grpo", "T21", "some-adapter"),
                         "This training task must start from the frozen base")
        for task in (*recipes.WARM_STARTS, *recipes.FOCUSED_REPLAY_TASKS, "T41", "T42"):  # Unchanged for the others.
            self.assertIsNone(group_model.grpo_start_error("grpo", task, "some-adapter"))


if __name__ == "__main__":
    unittest.main()
