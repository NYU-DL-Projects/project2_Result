"""Preserve fragile, already-correct greedy answers while learning from confirmed greedy errors."""
from pathlib import Path
from greedy_decision_grpo import PLAN as SOURCE
from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from repair_guard_sampling import screen
from repair_guard_training import full_batches, train

PLAN=dict(SOURCE,task="T109",parent_task="T107",parent="12-07-13-15_D_grpo-reward-sampling-T107-fromT106-greedy-decisions",
          arm="diffuse",weight="e86ed2d7e2770b972850e25f8f1bbf6caa0a659bbada1a820e670fa5b8d1f554",
          feature="protect-decisions",train_seed=10903,rewards={"repair":split_premium,"protected":split_premium},
          reward_screen=screen,scheduled_runner=train,make_batches=full_batches,
          train_guidance="Paired natural samples on greedy errors and training-only anchors, independent final-outcome confirmation",
          protocol=("Start from T107 diffuse step 3. Greedily recheck the 1,484 eligible training expressions. "
                    "Sample G8 on every greedy miss and on a fixed 60 anchor candidates per template. On misses "
                    "retry up to twice if necessary. For an error, seek an alternative model-written result digit "
                    "with a higher terminal exact-answer rate than the greedy digit after the same prefix. For a "
                    "correct anchor, seek a competing digit whose terminal exact-answer rate is lower. Require a "
                    "gap of at least 0.5 both in ordinary samples and in fresh independent groups of four per digit. "
                    "Proceed with at least six confirmed repairs and six guards, including three hard repairs "
                    "and two hard guards. Both arms use three full-batch diffuse GRPO updates with identical "
                    "weights on repair questions. Measure native digit margins at the same prefixes before and after each arm. Protected adds guard gradients with one quarter of the repair "
                    "weight in aggregate. Compare exact accuracy, hard accuracy, and which greedy answers changed. "
                    "Promote one endpoint only if it improves on T107's 295/300 development score, or ties 295 "
                    "with at least 47 correct linked hard answers. Require all 50 hard traces linked and at least "
                    "46 correct linked in either case. Rank by overall, correct linked, then repair."))
if __name__=="__main__":
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
