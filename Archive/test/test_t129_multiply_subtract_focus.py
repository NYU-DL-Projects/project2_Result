"""Tests for T129: T124's GRPO from T121's saved SFT adapter, with 6 of 8 questions per update on DD * DD - DD."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import group_recipes as recipes
import group_workflow as workflow


class T129MultiplySubtractFocus(unittest.TestCase):
    def test_recipe_is_t124s_for_200_scheduled_updates(self):
        settings = recipes.recipe("T129")
        t124 = recipes.recipe("T124")
        self.assertEqual(replace(settings, steps=t124.steps, passes=t124.passes), t124)
        self.assertEqual((settings.steps, settings.passes, settings.lr), (200, 0, recipes.recipe("T124").lr))
        self.assertEqual(settings.trainable_count, 964_608)
        self.assertIn("T129", recipes.SFT_CONTINUATIONS)
        self.assertIn("T129", recipes.SCHEDULED_GRPO_TASKS)
        self.assertNotIn("T129", recipes.FOCUSED_REPLAY_TASKS)  # It does not read a parent's training log.
        self.assertIn("T129", recipes.REFERENCE_REWARD_TASKS)
        self.assertEqual((recipes.SOURCES["T129"], recipes.PARENTS["T129"]), (("T121",), "T121"))
        self.assertEqual(recipes.controls_for("T129"), ("T121", "T124", "T129"))
        self.assertIn("T129", recipes.GROUPS["E"])

    def test_schedule_visits_every_multiply_subtract_question_four_times(self):
        rows = workflow.read_rows(KIT / "train.csv")
        template = {row["id"]: recipes.template_of(row["expression"]) for row in rows}
        meta, schedule = workflow.multiply_subtract_schedule(rows, steps=200, seed=42)
        self.assertEqual(len(schedule), 200)
        self.assertTrue(all(len(batch) == 8 == len(set(batch)) for batch in schedule))
        self.assertTrue(all(sum(template[key] == "DD * DD - DD" for key in batch) == 6 for batch in schedule))
        counts = Counter(key for batch in schedule for key in batch)
        multiply_subtract = [key for key in template if template[key] == "DD * DD - DD"]
        self.assertEqual({counts[key] for key in multiply_subtract}, {4})
        others = [key for key in counts if template[key] != "DD * DD - DD"]
        self.assertEqual((len(others), max(counts[key] for key in others)), (400, 1))
        self.assertEqual(meta["multiply_subtract_passes"], 4)
        self.assertEqual(schedule, workflow.multiply_subtract_schedule(rows, steps=200, seed=42)[1])

    def test_the_grpo_worker_needs_the_saved_sft_adapter(self):
        import group_model
        self.assertIsNone(group_model.grpo_start_error("grpo", "T129", "checkpoints/T121/sft-adapter"))
        self.assertEqual(group_model.grpo_start_error("grpo", "T129", None), "T129 GRPO starts from its saved adapter")


if __name__ == "__main__":
    unittest.main()
