"""Identify a pair of written products that drops the tens-place zero."""
from group_recipes import TEMPLATES, template_of
from linked_surface import working_equations
from opening_signal import split_premium
from reward import parse_answer


def unscaled_pair(expression, completion):
    if template_of(expression) != TEMPLATES[-1]:
        return False
    first, second, _ = expression.split()[::2]
    multipliers = []
    for sides in working_equations(completion.splitlines()):
        for left, right in zip(sides, sides[1:]):
            if not isinstance(left, tuple) or left[0] != "Mult" or not isinstance(right, str):
                continue
            _, x, y = left
            if x == first and isinstance(y, str):
                multipliers.append(y)
            elif y == first and isinstance(x, str):
                multipliers.append(x)
    return (len(multipliers) >= 2 and multipliers[0] == second[0]
            and second[-1] in multipliers[1:] and second[0] + "0" not in multipliers)


def place_reward(expression, completion, gold, correct_work_reward=1.1):
    if parse_answer(completion) != gold and unscaled_pair(expression, completion):
        return -0.75
    return split_premium(expression, completion, gold, correct_work_reward)


def materially_demoted(group):
    return any(old > new and change <= -0.1 for old, new, change in
               zip(group["original"], group["proposed"], group["advantage_change"], strict=True))
