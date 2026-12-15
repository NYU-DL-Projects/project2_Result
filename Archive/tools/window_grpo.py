"""Test whether terminal reinforcement on two adjacent decisions repairs carry-like final errors."""
from pathlib import Path
from mixed_panel_grpo import run_pair
from repair_guard_grpo import PLAN as SOURCE
from opening_signal import split_premium
from window_sampling import screen
from window_training import train,batches

PLAN=dict(SOURCE,task='T111',feature='adjacent-digits',train_seed=11103,
          rewards={'first':split_premium,'window':split_premium},make_batches=batches,
          scheduled_runner=train,reward_screen=screen,
          train_guidance='Up to eight two-digit paths the frozen model proposes on training errors, independently verified with final labels.',
          protocol=('Start from T107 diffuse. Reuse its frozen greedy completions from the T109 training census. '
                    'On each missed training question, locate consecutive digit tokens in the last written equation result before FINAL. '
                    'At each position, branch to either of the two most likely other digits, then one of the two most likely following digits under the deployment repetition setting. '
                    'Rank candidates by the model probability of the two-token path. Compare up to eight candidates with the original path. '
                    'Independently confirm a final-success gain of at least two of four twice. Hard questions also require the existing linked split format. '
                    'Require four confirmed questions, two where previous random draws never reached the final label, and two where both digits change. '
                    'Use the same successful groups in four full-batch GRPO updates. The first arm credits the first token; the window arm credits the joint probability of the two. '
                    'Keep unconstrained greedy decoding. Promote above 295/300 development or at 295 with 47 correct linked hard answers. '
                    'Require all 50 hard outputs linked and at least 46 correct linked. Rank by overall, correct linked, then first.'))
if __name__=='__main__':
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
