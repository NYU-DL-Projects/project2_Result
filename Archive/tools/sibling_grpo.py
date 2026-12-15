"""Recover complementary answers from related training checkpoints with independent on-actor terminal rewards."""
from pathlib import Path
from mixed_panel_grpo import run_pair
from repair_guard_grpo import PLAN as SOURCE
from sibling_sampling import PARENT,ACTOR,screen
from sibling_training import train,batches
from opening_signal import split_premium

PLAN=dict(SOURCE,task='T112',parent_task='T109',parent=PARENT,arm=ACTOR,weight='d0ae821d1e66d61f00ae40d0f10856506fbae2523faf9f4e20965b9c793ae39a',
          feature='sibling-forks',train_seed=11203,rewards={'ordinary':split_premium,'guard-kl':split_premium},
          make_batches=batches,scheduled_runner=train,reward_screen=screen,
          train_guidance='Alternate next tokens proposed by original training-set replays; actor top eight and independent final-label checks.',
          protocol=('Use the same Q21-check prompt as T109 repair. On the 1,484 fitting questions, use sibling checkpoints only to propose an alternative first differing token on trajectories with differing final success. '
                    'Require both options in the actor’s top eight; do not imitate donor completions. Verify terminal success on two independent rounds of four actor continuations per option. For hard questions also require linked split formatting. '
                    'Use at least five successful repairs including three hard and eight fragile correct guards including three hard. Four GRPO updates credit the actor’s independently supported repair token. '
                    'The matched treatment adds forward KL with coefficient 0.25 to the frozen actor’s full next-token distribution on confirmed guard prefixes. '
                    'Promote above 295/300 development, or at 295 with 47 correct linked hard answers. Require 50 hard traces linked and at least 46 correct linked; rank by overall, correct linked, then ordinary.'))
if __name__=='__main__':
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
