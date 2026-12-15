"""Test transfer from final-label training on original single multiplication questions to two-operation questions."""
from pathlib import Path
from mixed_panel_grpo import run_pair
from repair_guard_grpo import PLAN as SOURCE
from opening_signal import split_premium
from product_overlap_sampling import screen
from product_overlap_training import train,batches

PLAN=dict(SOURCE,task='T113',feature='factor-overlap',train_seed=11303,
          rewards={'equal':split_premium,'shared':split_premium},make_batches=batches,
          scheduled_runner=train,reward_screen=screen,
          train_guidance='Terminal-label GRPO only on course-provided single multiplication expressions; compare sampling weights by original factor overlap.',
          protocol=('Start from T107 diffuse. Find original single multiplication training questions whose two written factors match the first factor and either digit of the second factor of at least one original multiply-subtract fitting question. '
                    'Use expressions only for this grouping. Never use the product label from one question to check a line on another. '
                    'Within each stratum select up to 24 original single multiplication questions where the competing written equation digit has the smallest model-logit gap under the deployed decoder. '
                    'Sample four terminal continuations for each of the two digits, then independently confirm an absolute terminal-exact gap of two of four with the same sign. '
                    'Require 24 confirmed questions, at least 10 per stratum and six with a native margin at most three logits. Four full-batch policy updates either weight each confirmed question equally or assign threefold weight to factor-sharing questions, then normalize. '
                    'Both arms see the same single-operation questions and completions. Observe transfer on hard questions with one unconstrained greedy completion. '
                    'Promote above 295/300 development or at 295 with 47 correct linked hard. Require all 50 hard traces linked and at least 46 correct linked. Rank by overall, correct linked, then equal.'))
if __name__=='__main__':
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
