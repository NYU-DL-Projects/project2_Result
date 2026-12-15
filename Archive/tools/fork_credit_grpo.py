"""Compare equal quantities of final-answer credit spread across written results or their sampled forks."""
from functools import partial
import json
from pathlib import Path
from random import Random

from group_recipes import TEMPLATES, template_of
from linked_outcome import suffix_trainer
from linked_outcome_grpo import PLAN as PARENT_PLAN
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from odds_screen import sample_groups
from opening_signal import split_premium
from place_value import linked_styles
from reward import parse_answer
from written_digit_forks import fork_positions, position_weights


def screen_forks(adapter, rows, messages, rewards, log):
    eligible = [row for row in rows if template_of(row["expression"]) == TEMPLATES[-1]
                and not row["expression"].split()[2].endswith("0")]
    sample = Random(8502).sample(eligible, 48)
    path = log / "frozen-screen.jsonl"
    stats = sample_groups(adapter, sample, messages, rewards, path, policy_type=MixedOpening)
    contrasts = covered = positive = negative = spread = forks = 0
    for row, line in zip(sample, path.read_text().splitlines(), strict=True):
        group = json.loads(line)
        q, label = row["expression"], int(row["answer"])
        if q != group["expression"]:
            raise ValueError("Frozen questions and completions differ")
        texts = group["texts"]
        delta, all_positions, branches = fork_positions(q, texts, label)
        contrasts += any(abs(w) * (8 / len(b) - 8 / len(a)) >= 1
                         for w, a, b in zip(delta, all_positions, branches, strict=True) if b)
        covered += any(parse_answer(t) == label and
                       linked_styles(q, t, exact_place=True, split_factor="second") for t in texts)
        positive += sum(x > 0 for x in delta)
        negative += sum(x < 0 for x in delta)
        spread += sum(map(len, all_positions))
        forks += sum(map(len, branches))
    stats.update(contrast_groups=contrasts, correct_linked_questions=covered, credited_draws=positive,
                 debited_draws=negative, diffuse_positions=spread, fork_positions=forks,
                 passed=contrasts >= 8 and covered >= 36 and stats["exact_priority_violations"] == 0)
    return stats


PLAN = dict(task="T91", parent_task="T90", feature="digit-forks",
            parent="12-07-03-35_D_grpo-reward-sampling-T90-fromT89-linked-outcomes",
            arm="control", weight="0b77fcbea99153304c4fbf15948ffa9bc970e43fb498a9389bc3700e5227af38",
            counts=(12, 12, 12, 12, 12, 60), panel_seed=9101, train_seed=229,
            rewards={"diffuse": split_premium, "fork": split_premium},
            reward_screen=screen_forks, retention_run=PARENT_PLAN["retention_run"],
            train_guidance=PARENT_PLAN["train_guidance"],
            protocol="Continue T90 control with its split reward, mixed G8 sampler and opening credit. "
                     "Use the identical written prefix of linked completions to find the positions where "
                     "draws sampled different decimal digits in an equation result. In groups where "
                     "participating draws include both correct and wrong final answers, assign each draw "
                     "twice its final-hit indicator minus twice their mean. Both arms distribute eight "
                     "units of token weight per participating draw. The diffuse arm spreads it across "
                     "all written result digits before FINAL. The fork arm limits it to actual digit "
                     "disagreements. Locations depend only on generated text. Only the supplied final "
                     "answer determines the sign. Before updates, require a change of at least one "
                     "unit of token advantage in at least 8 of 48 frozen training groups, correct "
                     "linked coverage in at least 36 and zero final-priority violations. Run one "
                     "official confirmation only for an endpoint above 291/300 development that keeps "
                     "at least 40 correct linked finals and at least 45 linked splits on the 47 "
                     "eligible development questions. Rank eligible arms by overall accuracy, correct "
                     "linked finals on all 50, multiply–subtract accuracy and then the diffuse arm.")


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    trainers = {name: partial(suffix_trainer, active=True, kit=kit,
                              credit_positions=partial(position_weights, concentrate=name == "fork"))
                for name in PLAN["rewards"]}
    run_pair(kit, trainers_by_arm=trainers, **PLAN)
