"""T86 grades written links between source-matched branches on multiply–subtract."""
from group_recipes import TEMPLATES, template_of
from literal_split import double_counted_final, literal_split_marks
from place_value import linked_styles
from linked_surface import working_equations
from reward import INVALID, parse_answer
from stop_after_work import stop_reward


def subtracts_branches(expression, completion):
    """Recognize a minus sign between the model's own two branch results."""
    common, second, _ = expression.split()[::2]
    tens = tuple(sorted((common, second[0] + "0")))
    ones = tuple(sorted((common, second[-1])))
    bindings = {}
    for sides in working_equations(completion.strip().splitlines()[:-1]):
        for left, right in zip(sides, sides[1:]):
            if not isinstance(right, str) or not isinstance(left, tuple):
                continue
            operator, x, y = left
            if not isinstance(x, str) or not isinstance(y, str):
                continue
            if operator == "Sub" and {bindings.get(x), bindings.get(y)} == {"tens", "ones"}:
                return True
            tokens = tuple(sorted((x, y)))
            role = None
            if operator == "Mult":
                role = "tens" if tokens == tens else "ones" if tokens == ones else None
            bindings[right] = role
    return False


def linked_credit(expression, completion, gold, correct_work_reward=1.1):
    baseline = stop_reward(expression, completion, gold, correct_work_reward)
    if template_of(expression) != TEMPLATES[-1] or expression.split()[2][-1] == "0":
        return baseline
    final = parse_answer(completion)
    if final in (INVALID, gold) or double_counted_final(expression, completion, final):
        return baseline
    if "both_with_original_factor" not in literal_split_marks(expression, completion):
        return baseline
    stages = set()
    linked = linked_styles(expression, completion, progress=stages, exact_place=True, split_factor="second")
    if linked:
        return max(baseline, 0.78)
    if "added" in stages:
        return max(baseline, 0.62)
    if subtracts_branches(expression, completion):
        return 0.20
    return max(baseline, 0.40)
