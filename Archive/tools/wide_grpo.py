"""Weight genuine greedy outcome contrasts by the close competition between two generated digits."""
from functools import partial
from pathlib import Path
from mixed_panel_grpo import run_pair
from sibling_grpo import PLAN as SOURCE
from opening_signal import split_premium
from wide_sampling import collect
from wide_training import train,batches

PLAN=dict(SOURCE,task='T114',parent_task='T113',parent='12-07-15-17_D_grpo-reward-sampling-T113-fromT107-factor-overlap',arm='equal',
          weight='2c6397c0f2497293410dd0e3ce6b6b208b39c2c5d6c5f50987c38a61c6fba848',feature='native-ambiguity',train_seed=11403,
          rewards={'equal':split_premium,'native':split_premium},make_batches=batches,scheduled_runner=train,
          reward_screen=partial(collect,parent='12-07-15-17_D_grpo-reward-sampling-T113-fromT107-factor-overlap',arm='equal'),
          train_guidance='Terminal-greedy contrasts and independent sampled confirmation at model-proposed digits across all fitting hard expressions.',
          protocol=('Recheck the whole 234-question fitting multiply–subtract pool. In each greedy trace identify the closest alternative digit after a written product or subtraction equals sign. '
                    'For each stage consider up to 28 questions, preferring greedy errors, then the lowest margins. '
                    'Use one native greedy continuation per digit, plus four independent stochastic continuations per digit; require a greedy final-success difference and a sampled difference of at least two of four in the same direction. '
                    'For each expression keep one confirmed stage. Require 20 distinct groups, six per stage, two greedy misses, and five each with ambiguity at least 0.5 and at most 0.2. '
                    'Compare equal group weight with weight proportional to max(0.05,4p(1-p)), where p is the two-option frozen next-digit probability. Four identical-schedule GRPO steps use the original completed final labels and split formatting. '
                    'Promote a checkpoint above 295/300 development or at 295 with at least 47 correct linked hard answers. Require 50 hard traces linked and at least 46 correct linked. Rank by overall, correct linked, then equal.'))
if __name__=='__main__':
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
