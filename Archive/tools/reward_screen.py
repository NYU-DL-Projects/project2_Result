"""Compare two GRPO rewards on exactly the same training completions."""
from itertools import combinations
from statistics import mean, stdev

from reward import parse_answer


def advantages(rewards, weight):
    center = mean(rewards)
    scale = stdev(rewards) + 1e-4
    return [weight * (r - center) / scale for r in rewards]


def preference(a, b):
    return (a > b) - (a < b)


def compare_group(expression, texts, gold, control, candidate):
    if len(texts) != 8:
        raise ValueError("The matched pilot uses groups of eight")
    correct = [parse_answer(text) == gold for text in texts]
    weight = 1.0 if 0 < sum(correct) < len(correct) else 0.25
    original = [control(expression, text, gold, 1.1) for text in texts]
    proposed = [candidate(expression, text, gold, 1.1) for text in texts]
    before, after = advantages(original, weight), advantages(proposed, weight)
    shifts = [b - a for a, b in zip(before, after)]
    raised = [i for i in range(len(texts)) if proposed[i] > original[i]]
    changed_pairs = 0
    violations = 0
    for i, j in combinations(range(len(texts)), 2):
        prior = preference(original[i], original[j])
        new = preference(proposed[i], proposed[j])
        changed_pairs += new != prior
        if correct[i] != correct[j]:
            violations += (new if correct[i] else -new) <= 0
    return dict(changed_draws=sum(a != b for a, b in zip(original, proposed)),
                changed_pairs=changed_pairs, exact_priority_violations=violations,
                max_shift=max(map(abs, shifts)), credits_raised=raised,
                meaningful=any(shifts[i] >= 0.1 for i in raised),
                exact=sum(correct), group_weight=weight, original=original,
                proposed=proposed, advantage_change=shifts)


def summarize(groups):
    return dict(groups=len(groups), draws=8*len(groups),
                changed_draws=sum(g["changed_draws"] for g in groups),
                changed_preference_groups=sum(g["changed_pairs"] > 0 for g in groups),
                meaningful_groups=sum(g["meaningful"] for g in groups),
                exact_priority_violations=sum(g["exact_priority_violations"] for g in groups))
