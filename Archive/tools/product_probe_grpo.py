"""T105 tests terminal-outcome product choices against the T104 subtraction control."""
from functools import partial
from pathlib import Path

from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from product_branch_sampling import screen
from shared_digit_rollouts import train_shared
from subtraction_fork_grpo import PLAN as PARENT_PLAN, batches

PLAN = dict(PARENT_PLAN, task="T105",parent_task="T104",feature="product-probe",
            parent="12-07-12-12_D_grpo-reward-sampling-T104-fromT103-subtraction-fork",
            arm="subtraction",weight="491be16b77643d1f7814e16bb3e95dc913aec179a680b6a3ed09fb66d8ab0460",
            counts=(12,12,24,12,24,72),panel_seed=10501,train_seed=10503,
            rewards={"control":split_premium,"product":split_premium},reward_screen=screen,
            make_batches=batches,scheduled_runner=partial(train_shared,arms=("control","product"),branch_arm="product"),
            train_guidance="T104 natural G8 with a conditional retry; two model-proposed product digits probed separately",
            protocol=("Use T104 subtraction step 39 and its fixed prompt. Exclude its training panel and both "
                      "evaluation splits. On the first natural draw of each eligible training expression, "
                      "choose the written product position with the largest runner-up digit probability, at "
                      "least 0.001. Keep the literal prefix and sample four free endings from each of the "
                      "two model-proposed digits. Score endings only against the supplied final answer. "
                      "If the rates differ by at least 0.5, assign matching natural draws a signed shift of "
                      "8 × (branch hit rate − mean of the two hit rates). "
                      "Transfer the shift from the draw-wide allocation to this one digit, protecting T104's "
                      "active subtraction decisions and preserving the total signed weight per draw. Neither "
                      "arm trains on the deliberately branched probes. Require at least ten distinct training "
                      "expressions with changed credit and both signs before 39 matched shared-rollout "
                      "updates. Compare both greedy development endpoints. Qualify for one official check "
                      "above 293 overall, with 50 linked hard traces and at least 45 correct linked; rank by "
                      "overall, correct linked, then control."))

if __name__=="__main__":
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
