"""Partial credit for a literal first tens product and a separate ones product."""
from group_recipes import TEMPLATES, template_of
from linked_surface import equation_sides, working_equations
from literal_split import double_counted_final
from reward import INVALID, parse_answer
from stop_after_work import stop_reward


def split_start(expression, text):
    if template_of(expression) != TEMPLATES[-1]:
        return False
    common, second, _ = expression.split()[::2]
    # A zero ones digit makes the full product indistinguishable from its tens product.
    if second[-1] == "0":
        return False
    line = next((s for s in text.splitlines() if s.strip()), "")
    sides = equation_sides(line)
    if len(sides) != 2 or not isinstance(sides[1], str):
        return False
    tens = second[0] + "0"
    return sides[0] in (("Mult", common, tens), ("Mult", tens, common))


def branch_reward(expression, text, gold, correct_work_reward=1.1):
    base = stop_reward(expression, text, gold, correct_work_reward)
    final = parse_answer(text)
    if final == INVALID or not split_start(expression, text):
        return base
    if double_counted_final(expression, text, final):
        return base
    common, second, _ = expression.split()[::2]
    ones = second[-1]
    other_term = (("Mult", common, ones), ("Mult", ones, common))
    following = text.strip().splitlines()[1:-1]
    separate_ones = any(len(sides) == 2 and sides[0] in other_term and isinstance(sides[1], str)
                        for sides in working_equations(following))
    if final == gold:
        return max(base, 1.20) if separate_ones else base
    return max(base, 0.28 if separate_ones else 0.22)
