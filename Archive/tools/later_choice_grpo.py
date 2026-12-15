"""Matched ordinary and warmer result-digit sampling from the same T92 fork checkpoint."""
from functools import partial
from pathlib import Path

from fork_credit_grpo import PLAN as BASE
from later_digit_sampler import ResultDigits
from linked_outcome import suffix_trainer
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from paired_late_screen import screen_pair
from training_history_panel import MIXED_EXPRESSIONS
from written_digit_forks import position_weights


def screen_late(adapter, rows, messages, rewards, log):
    return screen_pair(adapter, rows, messages, rewards, log, MIXED_EXPRESSIONS)


PLAN = dict(
    BASE,
    task="T93", parent_task="T92", feature="later-digits",
    parent="12-07-04-04_D_grpo-reward-sampling-T92-fromT90-history-forks",
    weight="d08fe7930d84cb8ad41ed4707c80449eb1b332afe710d29f95b3ef8a71895d3b",
    arm="fork", rewards={"ordinary": split_premium, "warmer": split_premium},
    panel_seed=9301, train_seed=233, hard_priority=MIXED_EXPRESSIONS, priority_count=32,
    reward_screen=screen_late,
    protocol=(
        "Both arms use T92 fork's checkpoint, split reward, opening credit and terminal credit on "
        "written digits where linked completions diverge. Within each group of eight draws, the "
        "warmer arm explores digits at temperature 1.7 on two of four ordinary-opening draws and "
        "two of four guided-opening draws. This applies only to the result after the third or fourth "
        "written equals sign on eligible multiply–subtract questions. It preserves the total "
        "probability of choosing a digit and the probabilities of all other tokens. The ordinary "
        "arm samples as in T92. Compare both frozen samplers on the same 32 training expressions, "
        "16 previously mixed and 16 others, with a shared seed for each batch. Require at least "
        "eight warmer groups where alternative later digits after the same written prefix have "
        "a terminal success-rate difference of at least 0.5, a net gain of at least three such "
        "groups, a correct linked draw on at least 28 questions, at least 90% of ordinary linked "
        "draws and zero final-answer priority violations. Only then run 30 updates in each arm. "
        "Use the final training label only. Confirm one endpoint on official validation only if "
        "the development score exceeds 292/300, with all 50 multiply–subtract outputs still linked "
        "and at least 44 correct linked finals. Rank by overall accuracy, correct linked finals, "
        "then the ordinary arm. Use unconstrained greedy decoding throughout evaluation."
    ),
)


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    trainers = {
        arm: partial(suffix_trainer, active=True, kit=kit,
                     credit_positions=partial(position_weights, concentrate=True),
                     sampling_policy=policy)
        for arm, policy in (("ordinary", MixedOpening), ("warmer", ResultDigits))
    }
    run_pair(kit, trainers_by_arm=trainers, **PLAN)
