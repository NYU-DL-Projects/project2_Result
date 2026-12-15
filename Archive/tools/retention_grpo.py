"""T86. Reward sustained split chains and measure whether the endpoint retains them."""
from pathlib import Path

from linked_credit import linked_credit
from mixed_panel_grpo import run_pair
from odds_grpo import PLAN as ODDS_PLAN, rollout_trainer
from odds_screen import screen
from stop_after_work import stop_reward


PLAN = dict(
    task="T86", parent_task="T84", feature="retain-chain",
    parent=ODDS_PLAN["parent"], arm=ODDS_PLAN["arm"], weight=ODDS_PLAN["weight"],
    counts=(12, 12, 12, 12, 12, 60), panel_seed=8601, train_seed=211,
    rewards={"control": stop_reward, "carry-chain": linked_credit},
    audited_trainer=rollout_trainer, reward_screen=screen, train_guidance=ODDS_PLAN["train_guidance"],
    retention_run="12-07-02-26_D_grpo-reward-sampling-T85-fromT84-branch-odds",
    protocol="Both arms use the T85 full-support sampler. Only the treatment changes credit for wrong "
             "finals after both source-matched products. It pays 0.20 for subtracting the two written "
             "partial products, up to 0.40 for writing them, 0.62 for adding them and 0.78 for carrying "
             "their sum into the requested subtraction and FINAL. Correct finals retain their existing "
             "priority, including 1.40 for a correct linked split. Run only if at least four of 16 fresh "
             "frozen groups increase a newly credited draw's weighted advantage by 0.1 and no incorrect "
             "final ties or beats a correct one. Keep T85's 16 reference expressions out of training and "
             "replay both endpoints on those same questions at the original seed. Compare correctly "
             "linked draws, correct linked greedy finals and overall exact accuracy to the parent and "
             "matched control. Treat a gain in accuracy accompanied by lost chain retention as a tradeoff. "
             "If an endpoint exceeds 282/300 on development, confirm the better endpoint once on official "
             "validation. Break ties by correct linked greedy finals, then hard accuracy, then control.",
)

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
