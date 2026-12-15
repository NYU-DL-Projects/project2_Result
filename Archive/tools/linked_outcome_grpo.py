"""T90. Contrast final outcomes once an independently generated split is in progress."""
from functools import partial
import json
from pathlib import Path
from random import Random

from group_recipes import TEMPLATES, template_of
from linked_outcome import linked_outcomes, suffix_trainer
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from mixed_place_grpo import PLAN as PREVIOUS
from odds_screen import sample_groups
from opening_signal import split_premium
from place_value import linked_styles
from reward import parse_answer


def screen_linked_outcomes(adapter, rows, messages, rewards, log):
    eligible = [r for r in rows if template_of(r["expression"]) == TEMPLATES[-1]
                and r["expression"].split()[2][-1] != "0"]
    selected = Random(8502).sample(eligible, 32)
    path = log / "frozen-screen.jsonl"
    stats = sample_groups(adapter, selected, messages, rewards, path, policy_type=MixedOpening)
    groups = [json.loads(line) for line in path.read_text().splitlines()]
    contrasts = covered = positive = negative = 0
    for row, group in zip(selected, groups, strict=True):
        q, gold = row["expression"], int(row["answer"])
        if q != group["expression"]:
            raise ValueError("The frozen G8 group differs from its training question")
        delta = linked_outcomes(q, group["texts"], gold)
        contrasts += max(map(abs, delta)) >= 1.0
        covered += any(parse_answer(t) == gold and linked_styles(q, t, exact_place=True, split_factor="second")
                       for t in group["texts"])
        positive += sum(x > 0 for x in delta)
        negative += sum(x < 0 for x in delta)
    stats.update(outcome_contrasts=contrasts, correct_linked_questions=covered, credited_draws=positive,
                 debited_draws=negative, passed=contrasts >= 6 and covered >= 24
                 and stats["exact_priority_violations"] == 0)
    return stats


PLAN = dict(task="T90", parent_task="T89", feature="linked-outcomes",
            parent="12-07-03-13_D_grpo-reward-sampling-T89-fromT87-mixed-opening",
            arm="control", weight="af0ca29c4c1bce53b45fc0310bd9abd11303af3b90d584d57c7eb47e15f89a3c",
            counts=(12,12,12,12,12,60), panel_seed=9001, train_seed=229,
            rewards={"control":split_premium, "suffix":split_premium},
            reward_screen=screen_linked_outcomes, retention_run=PREVIOUS["retention_run"],
            train_guidance=PREVIOUS["train_guidance"],
            protocol="Pair T89’s mixed G8 sampling, 16-fold opening decision credit and 2.00 reward "
                     "for a correct linked split. In the treatment only, if linked draws for the same "
                     "expression have both correct and incorrect final answers, add twice the "
                     "difference between that draw’s final-answer indicator and the mean among "
                     "its linked siblings to GRPO credit on generated digit tokens after the first "
                     "equals sign. Early operand tokens and punctuation keep their original credit. "
                     "Only the supplied final answer determines success. Intermediate values are "
                     "opaque identifiers in the structural link check. Require at least 6 of 32 "
                     "frozen training groups with a change of at least one advantage unit, "
                     "24 groups with a correct linked split and zero final-priority violations. "
                     "Compare both arms on the same 300 unconstrained greedy development outputs "
                     "and the original 16 held-aside training questions. An endpoint qualifies for "
                     "one official validation run if it exceeds the parent’s 289/300 development "
                     "score, retains at least 40 correct linked finals and writes linked splits on "
                     "at least 45 of the 47 nonzero-ones multiply–subtract questions. Among eligible "
                     "arms, choose overall accuracy, then correct linked finals, hard accuracy and control.")


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    variants = {arm: partial(suffix_trainer, active=arm == "suffix", kit=kit) for arm in PLAN["rewards"]}
    run_pair(kit, trainers_by_arm=variants, **PLAN)
