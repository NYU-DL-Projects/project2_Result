"""Compare credit on one policy-proposed number token with credit distributed across its continuation."""
from pathlib import Path

from explicit_decision_training import full_batches, train
from greedy_decision_grpo import PLAN as SOURCE
from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from unresolved_decision_bank import screen

PLAN = dict(SOURCE, task="T108", feature="challenger-digits", train_seed=10803,
            rewards={"suffix":split_premium,"decision":split_premium}, reward_screen=screen,
            scheduled_runner=train, make_batches=full_batches,
            train_guidance="Balanced exploration of model-proposed digit alternatives on all 22 frozen greedy training errors",
            protocol=("Start from the same T106 diffuse checkpoint as the T107 census. On training "
                      "expressions T107 missed greedily, including seven missed multiply–subtract cases that natural sampling could not resolve, rank up to three different "
                      "written equation results by the frozen model's own next-digit uncertainty. Try up to "
                      "two alternative digits per result. Sample four unconstrained continuations per option, "
                      "then independently confirm promising pairs with four fresh continuations per option. "
                      "Count terminal exact answers and, on multiply–subtract, require a literal linked split. "
                      "Both blocks must favor the challenger by at least two successes. Require six confirmed "
                      "training expressions, including three multiply–subtract and two previously unresolved cases. Compare three matched "
                      "full-batch updates on the same confirmed continuations. Suffix distributes the centered "
                      "terminal outcome over the explored digit and remaining tokens. Decision puts that mass on "
                      "the explored digit. Use the balanced sampling proposal for that digit in both arms. "
                      "Promote one endpoint above 293/300 development with all 50 hard traces linked and at "
                      "least 45 correct linked. Rank by overall, correct linked, then suffix."))

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
