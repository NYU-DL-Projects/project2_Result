"""Test whether differential terminal credit can compensate for repeated digits in the greedy decoder."""
from pathlib import Path
from decoder_digit_bank import screen
from decoder_digit_training import batches,train
from greedy_decision_grpo import PLAN as SOURCE
from mixed_panel_grpo import run_pair
from opening_signal import split_premium

PLAN=dict(SOURCE,task="T110",feature="repeat-margin",train_seed=11003,
          rewards={"equal":split_premium,"weighted":split_premium},scheduled_runner=train,make_batches=batches,
          reward_screen=screen,train_guidance="T108 model-proposed pairs; independent final rewards under the actual 1.1 repetition processor",
          protocol=("Start at the same T106 diffuse checkpoint as T108 and replay its 17 previously "
                    "confirmed model-proposed training choices. Request raw logits and actual processed greedy "
                    "scores at each prefix. For each candidate, draw four fresh continuations per digit at "
                    "temperature 1 with the deployed repetition penalty. Require the alternative to improve "
                    "terminal outcomes by at least two of four. On multiply–subtract require a correctly "
                    "formatted linked split and exact final answer. Confirm at least six questions, including "
                    "four where the decoder reduces the alternative's margin by at least one logit and two "
                    "below that cutoff. Both arms use the same balanced G8 draws. Give equal weight per "
                    "question or multiply the weight by one plus the margin reduction capped between zero and "
                    "two, then normalize to the same total. Six clipped GRPO updates train the sampled digit. "
                    "Measure changes to actual greedy choices. Keep the course greedy settings during evaluation. "
                    "Promote one endpoint only above 295/300 development, or at 295 with 47 correct linked hard "
                    "answers. Require all 50 linked and at least 46 correct linked. Rank by overall, correct "
                    "linked, then equal."))
if __name__=='__main__':
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
