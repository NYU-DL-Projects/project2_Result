"""Retain opening credit on contested decisions and test ordinary credit on unanimous ones."""
from functools import partial
import json
from pathlib import Path
from random import Random

from group_recipes import TEMPLATES, template_of
from later_choice_grpo import PLAN as PREVIOUS
from linked_outcome import suffix_trainer
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from odds_screen import sample_groups
from opening_signal import split_premium
from training_history_panel import MIXED_EXPRESSIONS
from unanimous_opening import OpeningProbe, UnanimousOpening, summarize_probe
from written_digit_forks import position_weights


def screen_rows(rows):
    eligible = [r for r in rows if template_of(r["expression"])==TEMPLATES[-1]
                and not r["expression"].split()[2].endswith("0")]
    rng = Random(9502)
    sample = rng.sample([r for r in eligible if r["expression"] in MIXED_EXPRESSIONS], 16)
    sample += rng.sample([r for r in eligible if r["expression"] not in MIXED_EXPRESSIONS], 16)
    rng.shuffle(sample)
    return sample


def screen_opening_pressure(adapter, rows, messages, rewards, log):
    selected = screen_rows(rows)
    path = log / "frozen-screen.jsonl"
    stats = sample_groups(adapter, selected, messages, rewards, path, policy_type=OpeningProbe,
                          batch_seed=9503)
    groups = [json.loads(line) for line in path.read_bytes().splitlines()]
    stats.update(summarize_probe(selected, groups, stats["branch_sampling"]["opening_batches"]))
    stats["passed"] = (stats["material_groups"]>=6 and stats["downward_groups"]>=3
                       and stats["correct_linked_questions"]>=28 and stats["exact_priority_violations"]==0)
    return stats


PLAN = dict(
    PREVIOUS, task="T95", feature="unanimous-opening", panel_seed=9501,
    rewards={"ordinary": split_premium, "conditional": split_premium},
    reward_screen=screen_opening_pressure,
    protocol=(
        "Start from T92 fork step 30 with its mixed guided/native opening sampler. Retain its "
        "terminal reward, extra credit for correct linked splits and final-answer credit at "
        "competing result digits. T93 and T94 added later digit alternatives that rarely rescued "
        "a wrong answer. Here both arms sample normally. T92 multiplies the gradient of the opening "
        "zero decision by 16 even when all eight draws take the identical tens-first opening and "
        "only their later results vary. The conditional arm uses 1x on the opening decision in "
        "such unanimous groups, verified from the identical emitted token prefix and source-matched "
        "tens digit. Retain 16x in every contested group and the original loss everywhere else. "
        "On 32 fresh training questions measure the signed contribution of the extra 15x to the "
        "native zero log-odds, summed over the eight sampled draws before length normalization. "
        "Use the actual sampling probabilities and account for the guided channel's temperature "
        "derivative. Require absolute contribution of at least 0.02 in six groups including "
        "negative contributions in at least three, correct linked coverage in at least 28 and "
        "zero final priority violations. Only then train both arms for 30 updates. Evaluate one "
        "unconstrained greedy completion per question. Promote only above 292/300 on development "
        "with all 50 multiply–subtract chains linked and at least 44 correct linked finals. Rank "
        "by overall accuracy, correct linked finals, then ordinary."
    ),
)


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    trainers = {
        name: partial(suffix_trainer, active=True, kit=kit,
                      credit_positions=partial(position_weights, concentrate=True),
                      sampling_policy=policy)
        for name, policy in (("ordinary", MixedOpening), ("conditional", UnanimousOpening))
    }
    run_pair(kit, trainers_by_arm=trainers, **PLAN)
