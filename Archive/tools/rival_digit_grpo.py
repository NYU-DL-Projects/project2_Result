"""Test one plausible competing digit at one later position in a written split."""
from functools import partial
from pathlib import Path

from later_choice_grpo import PLAN as PREVIOUS
from linked_outcome import suffix_trainer
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from one_digit_rival import OneDigitRival
from opening_signal import split_premium
from paired_late_screen import screen_pair
from training_history_panel import MIXED_EXPRESSIONS
from written_digit_forks import position_weights


def screen_rival(adapter, rows, messages, rewards, log):
    return screen_pair(adapter, rows, messages, rewards, log, MIXED_EXPRESSIONS,
                       alternative=OneDigitRival, require_rescue=True)


PLAN = dict(
    PREVIOUS,
    task="T94", feature="single-rival", reward_screen=screen_rival,
    rewards={"ordinary": split_premium, "rival": split_premium},
    protocol=(
        "Start both arms from T92 fork step 30. Keep its fixed prompt, split reward and final-label "
        "credit on competing written result digits. In T93, heating every later result digit changed "
        "only three of 128 designated samples. T94 explores at most one digit on each of four draws "
        "per G8 group. Across those four draws, probe each combination of the third or fourth written "
        "equals sign and the first or second digit of its result. If the model's second-most-likely "
        "digit has at least one thousandth of the likelihood of its most likely digit, divide the "
        "log odds between those two by eight. Keep their total probability and all other token "
        "probabilities unchanged. The ordinary arm retains T92 sampling. Repeat the paired 32-question "
        "training screen with the T93 seeds. Count training questions where different digits after the "
        "same prefix lead to a difference of at least 0.5 in observed final-answer success rates. "
        "Require eight such rival groups, a net gain of three over ordinary, at least 28 questions "
        "with a correct linked final, at least 90% of the ordinary linked draws, and zero final-answer "
        "priority violations. Also require at least one question where a designated draw switches from "
        "an incorrect ordinary final to a correct linked final. If all criteria pass, make 30 updates "
        "per arm on the same 120 training questions. No intermediate is evaluated. An endpoint may "
        "advance to official validation only above 292/300 development with all 50 multiply–subtract "
        "outputs linked and at least 44 correct linked finals. Rank by overall correctness, correct "
        "linked finals, then ordinary. All evaluation is unconstrained single greedy decoding."
    ),
)


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    trainers = {
        name: partial(suffix_trainer, active=True, kit=kit,
                      credit_positions=partial(position_weights, concentrate=True),
                      sampling_policy=policy)
        for name, policy in (("ordinary", MixedOpening), ("rival", OneDigitRival))
    }
    run_pair(kit, trainers_by_arm=trainers, **PLAN)
