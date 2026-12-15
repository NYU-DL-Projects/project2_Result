"""Measure whether a verified alternative to the exact greedy decision can transfer to new questions."""
from pathlib import Path

from confirmed_fork_grpo import PLAN as PREVIOUS
from greedy_decision_bank import screen
from mixed_panel_grpo import run_pair

PLAN=dict(PREVIOUS,task="T107",parent_task="T106",parent="12-07-13-06_D_grpo-reward-sampling-T106-fromT104-confirmed-forks",
          arm="diffuse",weight="1cdb3949ea9baddfe035f01b08c7d194e6c6c2d6a6b55c98889d9333cd04c043",
          feature="greedy-decisions",counts=(250,250,250,250,250,234),
          exclude_parent_training=False,panel_seed=10701,train_seed=10703,reward_screen=screen,
          train_guidance="Native greedy training census; G8 on errors with up to two fresh retries",
          protocol=("Greedily answer all 1,484 eligible original training expressions, excluding the "
                    "16 retention questions and both evaluation splits. For each greedy miss, generate "
                    "a group of eight on the original fixed prompt, up to three groups until a candidate "
                    "appears. Require two naturally sampled result digits with an absolute terminal hit-rate "
                    "gap of at least 0.5. Their entire preceding token prefix must match the greedy output, "
                    "and the lower-return digit must be the one greedy actually selected. Four fresh "
                    "continuations per digit must reproduce the preference with a gap of at least 0.5. "
                    "Proceed with six distinct confirmed greedy mistakes, at least three multiply–subtract "
                    "and one other two-operation expression. Train diffuse and focused GRPO for three "
                    "full-batch updates on the same confirmed forks with equal signed reward mass. "
                    "Compare unconstrained greedy accuracy on 300 development questions. Qualify for "
                    "one official check above 293 overall with 50 hard splits linked and at least 45 "
                    "correct linked. Break ties by overall, correct linked, then diffuse."))

if __name__=="__main__":
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
