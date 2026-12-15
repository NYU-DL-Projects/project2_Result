"""T104 compares equal-mass final-label digit credit on shared T103 rollouts."""
from pathlib import Path

from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from shared_digit_rollouts import frozen_groups, train_shared


def batches(rows):
    return [[r["expression"] for r in rows[i:i+4]] for i in range(0,len(rows),4)]


PLAN = dict(task="T104", parent_task="T103", feature="subtraction-fork",
            parent="12-07-11-38_D_grpo-reward-sampling-T103-fromT92-adaptive-error",arm="ordinary",
            weight="50188a5617d31013b0ddf56bd1b4199d7e6587e033ae652f013615d51f075dd5",
            counts=(12,12,12,12,12,96), panel_seed=10401, train_seed=10403, exclude_parent_training=True,
            rewards={"ordinary":split_premium,"subtraction":split_premium}, reward_screen=frozen_groups,
            make_batches=batches,scheduled_runner=train_shared,
            retention_run="12-07-02-26_D_grpo-reward-sampling-T85-fromT84-branch-odds",
            train_guidance="T103 ordinary mixed opening, frozen common G8 conditional G16, temperature 1",
            protocol=("Sample a shared batch from T103 ordinary step 39 on 156 distinct training expressions "
                      "outside the parent panel, retention, development and official validation. Both arms "
                      "apply 39 matched clipped GRPO updates (ratio 0.8–1.2) to the identical sampled tokens "
                      "and behavior log probabilities. Preserve T103 scalar rewards and total digit credit. "
                      "Only when linked draws share the entire text before a final subtraction digit, diverge "
                      "on that digit, and differ in terminal exactness, relocate the existing signed digit "
                      "credit to the first such position. All other positions retain the ordinary allocation "
                      "when the rule is inapplicable. Only final labels determine hits. Promote one endpoint "
                      "if it exceeds 292/300 development with all 50 hard traces linked and at least 45 "
                      "correct linked. Break ties by overall, correct linked, then ordinary."))

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
