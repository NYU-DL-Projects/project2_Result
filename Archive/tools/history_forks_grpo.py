"""T92. Increase the frequency of training groups with competing linked final answers."""
from functools import partial
import json
from pathlib import Path
from random import Random

from fork_credit_grpo import PLAN as FORKS, screen_forks
from group_recipes import TEMPLATES, template_of
from linked_outcome import suffix_trainer
from mixed_panel_grpo import run_pair
from training_history_panel import MIXED_EXPRESSIONS
from written_digit_forks import fork_positions, position_weights


def screen_panel(eligible):
    history = set(MIXED_EXPRESSIONS)
    flagged = [r for r in eligible if r["expression"] in history]
    others = [r for r in eligible if r["expression"] not in history]
    rng = Random(9202)
    panel = rng.sample(flagged, 24) + rng.sample(others, 24)
    rng.shuffle(panel)
    return panel


def screen_history(adapter, rows, messages, rewards, log):
    eligible = [r for r in rows if template_of(r["expression"]) == TEMPLATES[-1]
                and not r["expression"].split()[2].endswith("0")]
    stats = screen_forks(adapter, screen_panel(eligible), messages, rewards, log)
    labels = {r["expression"]: int(r["answer"]) for r in rows}
    groups = {"previously_mixed": 0, "other": 0}
    for line in (log / "frozen-screen.jsonl").read_text().splitlines():
        g = json.loads(line)
        q = g["expression"]
        delta, diffuse, fork = fork_positions(q, g["texts"], labels[q])
        material = any(abs(w) * (8 / len(b) - 8 / len(a)) >= 1
                       for w, a, b in zip(delta, diffuse, fork, strict=True) if b)
        groups["previously_mixed" if q in MIXED_EXPRESSIONS else "other"] += material
    if sum(groups.values()) != stats["contrast_groups"]:
        raise ValueError("The two training-question strata must cover the screen")
    stats["contrast_by_history"] = groups
    return stats


PLAN = dict(FORKS, task="T92", feature="history-forks", panel_seed=9201, train_seed=233,
            hard_priority=MIXED_EXPRESSIONS, priority_count=32, reward_screen=screen_history,
            protocol="Use the same two final-answer credit rules and frozen T90 control as T91. "
                     "Choose 32 of the 60 multiply–subtract training questions from the 41 questions "
                     "that previously yielded both correct and wrong linked finals in verified T87, "
                     "T89 or T90 training draws. Sample 28 from the other eligible training expressions. "
                     "Both arms train on the identical panel. The model sees the usual expression and "
                     "fixed prompt. Historical outcomes affect only question selection. Screen 24 questions "
                     "from each stratum with fresh G8 draws, reporting contrasts in each. Require the "
                     "same T91 minimum of eight groups with a one-unit change, correct linked coverage "
                     "on at least 36 questions and zero priority violations. Both arms retain opening "
                     "credit and the reward for a correct linked split. Compare eight units of weight "
                     "spread over written result digits against the same weight on sampled digit "
                     "disagreements. Final-answer labels are the only correctness signal. Confirm one "
                     "endpoint on official validation only if development accuracy exceeds 291/300 and "
                     "it keeps at least 40 correct linked finals and 45 linked splits among the 47 eligible "
                     "questions. Rank eligible arms by overall accuracy, all correct linked finals, "
                     "multiply–subtract accuracy, then the diffuse arm.")


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    trainers = {name: partial(suffix_trainer, active=True, kit=kit,
                              credit_positions=partial(position_weights, concentrate=name == "fork"))
                for name in PLAN["rewards"]}
    run_pair(kit, trainers_by_arm=trainers, **PLAN)
