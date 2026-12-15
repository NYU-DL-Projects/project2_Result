"""T85. Compare split-start credit with measured exploration of the first product."""
from functools import partial
from pathlib import Path

from branch_odds import BranchOdds
from first_branch_reward import branch_reward
from mixed_panel_grpo import run_pair
from odds_screen import screen
from soft_zero_policy import soft_zero_trainer
from stop_after_work import stop_reward


def rollout_trainer(audit):
    policy = partial(BranchOdds, audit=audit, temperature=8.0)
    return partial(soft_zero_trainer, strength=2.5, policy_type=policy, nonzero_only=True)


PLAN = dict(
    task="T85", parent_task="T84", feature="branch-odds",
    parent="12-07-02-09_D_grpo-reward-sampling-T84-fromT83-first-branch",
    arm="soft-control", weight="585807a174d05fead2bcb4d0f710744b9bea5871621f93268a020083465e29fa",
    counts=(12, 12, 12, 12, 12, 60), panel_seed=8501, train_seed=211,
    rewards={"odds-control": stop_reward, "split-credit": branch_reward},
    audited_trainer=rollout_trainer, reward_screen=screen,
    train_guidance="On multiply–subtract prompts with a nonzero ones digit in the second factor, "
                   "when the model writes a first product up to one multiplier digit, divide the "
                   "zero token's log odds by eight and add 2.5. Apply the same transformation to "
                   "the following equals delimiter and space. Preserve every alternative.",
    protocol="Both arms share the same sampling distribution at initialization and the same prompts, "
             "questions, update budget and source checkpoint. Record guidance activations and native "
             "and guided token probabilities. Only the second arm awards additional source-digit and "
             "written-layout credit for a first tens equation or a pair of partial-product equations. "
             "Both retain 1.40 for a correct linked split. Greedy decoding is unconstrained. "
             "If either endpoint exceeds the earlier GRPO development high of 282/300, confirm the "
             "higher-scoring endpoint once on official validation. Break ties by multiply–subtract "
             "accuracy, then choose the control.",
)

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
