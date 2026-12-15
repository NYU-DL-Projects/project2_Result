"""Extra terminal credit when sampled linked splits can repair a frozen greedy error."""
from collections import defaultdict

from place_value import linked_styles
from reward import INVALID, parse_answer
from written_digit_forks import position_weights, result_digits


def rescue_offsets(question, texts, label, incumbent):
    """Contrast linked draws on opposite sides of a shared, written result-digit decision."""
    if len(texts) != 8:
        raise ValueError("Expected eight draws of the same expression")
    offsets = [0.] * len(texts)
    if incumbent is None or incumbent in (INVALID, label):
        return offsets
    outcomes = [parse_answer(text) for text in texts]
    alternatives = defaultdict(list)
    for i, (text, outcome) in enumerate(zip(texts, outcomes, strict=True)):
        if outcome not in (incumbent, label):
            continue
        if not linked_styles(question, text, exact_place=True, split_factor="second"):
            continue
        for prefix, digit in result_digits(text).values():
            alternatives[prefix].append((i, digit))
    selected = set()
    for branch in alternatives.values():
        for i, digit in branch:
            if any(other != digit and outcomes[j] != outcomes[i] for j, other in branch):
                selected.add(i)
    if selected:
        hit_rate = sum(outcomes[i] == label for i in selected) / len(selected)
        for i in selected:
            offsets[i] = 2 * (int(outcomes[i] == label) - hit_rate)
    return offsets


def rescue_weights(question, texts, label, ids, suffix_mask, digit_ids, *, misses, audit):
    base, weights = position_weights(question, texts, label, ids, suffix_mask, digit_ids,
                                     concentrate=True)
    if not any(base):
        return base, weights
    extra = rescue_offsets(question, texts, label, misses.get(question))
    if any(extra):
        if any(x*y <= 0 for x,y in zip(base,extra,strict=True) if y):
            raise ValueError("Greedy-rescue and ordinary final-answer credit must agree")
        audit.setdefault("greedy_rescues", []).append({
            "expression": question, "offsets": extra,
            "positive": sum(x>0 for x in extra), "negative": sum(x<0 for x in extra)
        })
    return [x+y for x,y in zip(base,extra,strict=True)], weights
