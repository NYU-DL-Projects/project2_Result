"""Replay T61's original and revised rewards on identical archived training draws."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parents[1]
KIT = ARCHIVE / "project2_starterkit"
sys.path.insert(0, str(KIT))

from fresh_hierarchy import G, REWARD_LEVELS, scalar_reward
from group_recipes import template_of, training_pool
from group_workflow import read_rows
from reward import INVALID, parse_answer


def replay(source):
    rows = read_rows(KIT / "train.csv")
    train_ids = set(training_pool(rows, "standard"))
    by_id = {row["id"]: row for row in rows if row["id"] in train_ids}
    groups = defaultdict(dict)
    totals = defaultdict(Counter)
    scores = defaultdict(lambda: defaultdict(Counter))
    with source.open() as stream:
        for line in stream:
            draw = json.loads(line)
            key, index, text = draw["id"], draw["draw"], draw["text"]
            row = by_id[key]
            if index not in range(G) or index in groups[key]:
                raise ValueError(f"Invalid draw for {key}: {index}")
            old = scalar_reward(row["expression"], text, row["answer"], "original")
            new = scalar_reward(row["expression"], text, row["answer"])
            valid = parse_answer(text) != INVALID
            groups[key][index] = old, new, valid
            for scope in ("all", template_of(row["expression"])):
                scores[scope]["original"][old] += 1
                scores[scope]["revised"][new] += 1
                totals[scope]["weak_equation_at_token_cap"] += new == 0.05 and not draw["finished"]
                totals[scope]["weak_equation_with_eos"] += new == 0.05 and draw["finished"]
    if groups.keys() != train_ids or any(len(g) != G for g in groups.values()):
        raise ValueError("Incomplete training groups")
    for key, group in groups.items():
        original, revised, valid = zip(*group.values())
        old_mixed, new_mixed = len(set(original)) > 1, len(set(revised)) > 1
        for scope in ("all", template_of(by_id[key]["expression"])):
            counts = totals[scope]
            counts["questions"] += 1
            counts["draws"] += len(group)
            counts["original_mixed"] += old_mixed
            counts["revised_mixed"] += new_mixed
            counts["newly_mixed"] += new_mixed and not old_mixed
            counts["lost_mixed"] += old_mixed and not new_mixed
            counts["all_finals_invalid"] += not any(valid)
            counts["newly_mixed_all_finals_invalid"] += new_mixed and not old_mixed and not any(valid)
            counts["questions_with_correct_final"] += 1.0 in revised
    return dict(source_run=source.parent.name, source_file=source.name,
                source_sha256=sha256(source.read_bytes()).hexdigest(),
                group_size=G, evaluation="offline replay of frozen-base training draws",
                results={scope: dict(counts, paid_tiers={
                    version: {str(tier): hist[tier] for tier in REWARD_LEVELS}
                    for version, hist in scores[scope].items()})
                    for scope, counts in totals.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draws", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.draws), indent=2))
