"""A second eight-draw block and a final-label-only tie-breaker for T103."""
from statistics import mean
from group_recipes import TEMPLATES, template_of
from place_value import linked_styles
from reward import INVALID, parse_answer


def needs_retry(texts, label):
    if len(texts) != 8:
        raise ValueError("Decide on a retry only after the initial eight draws")
    return all(parse_answer(t) != label for t in texts)


def distance_offsets(expression, texts, label):
    """Quarter-weight, centered capped proximity within a tied structural tier."""
    if len(texts) not in (8, 16):
        raise ValueError("A group must contain eight or sixteen completions")
    offsets = [0.] * len(texts)
    if len(texts) == 8:
        return offsets
    if not needs_retry(texts[:8], label):
        raise ValueError("Unexpected retry after a correct final")
    pred = [parse_answer(t) for t in texts]
    if label in pred or template_of(expression) != TEMPLATES[-1]:
        return offsets
    eligible = {i: -min(abs(p - label), 100) / 100 for i, p in enumerate(pred)
                if p != INVALID and linked_styles(expression, texts[i], exact_place=True,
                                                  split_factor="second")}
    if len(set(eligible.values())) > 1:
        center = mean(eligible.values())
        for i, proximity in eligible.items():
            offsets[i] = 0.25 * (proximity - center)
    return offsets
