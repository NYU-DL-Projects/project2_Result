"""T84. Compare split-start credit under identical, soft training guidance."""
from functools import partial
from pathlib import Path

from first_branch_reward import branch_reward
from mixed_panel_grpo import run_pair
from soft_zero_policy import soft_zero_trainer
from stop_after_work import stop_reward

PLAN = dict(
    task="T84", parent_task="T83", feature="first-branch",
    parent="12-07-01-54_D_grpo-reward-sampling-T83-fromT82-stop",
    arm="stop", weight="0590986380f1950dba7d5bed93a05cf41805a010aac0e5360ca6fd466e312d5d",
    counts=(12, 12, 12, 12, 12, 60), panel_seed=8401, train_seed=211,
    rewards={"soft-control": stop_reward, "first-branch": branch_reward},
    trainer_wrapper=partial(soft_zero_trainer, strength=6.0),
    train_guidance="For multiply–subtract only, add 6 to the zero and following equals-delimiter logits "
                   "after an independently written two-digit factor, multiplication sign and tens digit. "
                   "Every vocabulary token remains available. Replay uses the same normalized probabilities.",
    protocol="Both arms retain T83 stopping credit and the 1.40 correct linked split reward. Both use the "
             "same soft ending-zero bias only on multiply–subtract training draws. The treatment awards "
             "at least 0.22 for a wrong final after a standalone original-factor times literal tens equation, "
             "0.28 when a separate literal ones product follows, and 1.20 for such a pair with the correct "
             "final. Written full-plus-part double-counts are excluded from the new credit. The second "
             "factor must have a nonzero ones digit to earn it. Greedy evaluation is unconstrained.",
)

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
