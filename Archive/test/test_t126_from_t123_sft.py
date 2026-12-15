"""Check T126: T124's GRPO (unscaled advantages, correctness reward) from T123's own saved SFT adapter."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]

import group_recipes as recipes


class FromT123Sft(unittest.TestCase):
    def test_recipe_is_t123_with_t124s_two_grpo_changes(self):
        settings = recipes.recipe("T126")
        self.assertEqual((settings.scale_rewards, settings.reward), (False, "correctness"))
        self.assertEqual(replace(settings, scale_rewards=True, reward="starter"), recipes.recipe("T123"))
        self.assertEqual((settings.scale_rewards, settings.reward, settings.temperature, settings.lr),
                         (recipes.recipe("T124").scale_rewards, recipes.recipe("T124").reward,
                          recipes.recipe("T124").temperature, recipes.recipe("T124").lr))
        self.assertEqual((recipes.SOURCES["T126"], recipes.PARENTS["T126"]), (("T123",), "T123"))
        self.assertIn("T126", recipes.SFT_CONTINUATIONS)
        self.assertNotIn("T126", recipes.FRESH_FROM_SOURCE)
        self.assertIn("T126", recipes.REFERENCE_REWARD_TASKS)
        self.assertEqual(recipes.controls_for("T126"), ("T116", "T123", "T126"))

    def test_the_grpo_worker_accepts_the_saved_sft_adapter(self):
        import group_model
        self.assertIsNone(group_model.grpo_start_error("grpo", "T126", "checkpoints/T123/sft-adapter"))
        self.assertEqual(group_model.grpo_start_error("grpo", "T126", None), "T126 GRPO starts from its saved adapter")


if __name__ == "__main__":
    unittest.main()
