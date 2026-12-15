"""Independently confirmed natural result-digit forks on the same T105 training rollouts."""
from pathlib import Path

from mixed_panel_grpo import run_pair
from observed_branch_sampling import screen
from opening_signal import split_premium
from product_probe_grpo import PLAN as SOURCE
from confirmed_fork_training import full_batches, train

PLAN=dict(SOURCE,task="T106",feature="confirmed-forks",
          rewards={"diffuse":split_premium,"focused":split_premium},reward_screen=screen,
          make_batches=full_batches,scheduled_runner=train,
          protocol=("Start from T104 subtraction step 39. Reuse T105's 156 training questions, exact "
                    "sampled tokens, behavior probabilities, original behavior policy and training seed. In mixed "
                    "groups, find two naturally observed result digits after an identical generated prefix "
                    "with at least a 0.5 gap in final hit rates. Prefer cases where the successful digit "
                    "was tied or less frequent, then the earliest divergence. Sample four independent "
                    "continuations per digit. Apply extra token credit only if these independently favor "
                    "the same digit by at least 0.5. Require six changed questions, two confirmed minority-or-tied "
                    "winning digits and both signs. Use three full-batch updates on confirmed forks only. "
                    "Each digit receives its independently measured hit rate minus the two-branch mean, "
                    "divided equally across natural draws with that digit. Diffuse allocates each draw's "
                    "signed mass over its entire completion. Focused allocates the same mass to the single "
                    "decision. All other draws have zero loss. Use T104 as the frozen baseline. Promote one "
                    "endpoint above 293/300 development with all 50 hard traces linked and at least 45 "
                    "correct linked. Rank by overall, correct linked, then diffuse."),
          train_guidance="Exact replay of T105 natural draws; independent continuations of observed arithmetic-result forks")

if __name__=="__main__":
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
