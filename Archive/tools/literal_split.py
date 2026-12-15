"""Recognize literal split operands in a written trace. No intermediate is evaluated."""
import re

from linked_surface import equation_sides, working_equations
from place_value import linked_styles
from reward import INVALID, parse_answer
from soft_gate_pilot import hierarchy


def _products(term):
    if isinstance(term, str):
        return
    operator, left, right = term
    if operator == "Mult" and isinstance(left, str) and isinstance(right, str):
        yield tuple(sorted((left, right)))
    yield from _products(left)
    yield from _products(right)


def literal_split_marks(expression, completion):
    """Score copying the digits of the second factor, as requested by the Q21 prompt."""
    match = re.fullmatch(r"([1-9][0-9]) \* ([1-9][0-9]) - [1-9][0-9]", expression)
    if not match:
        return set()
    common, split = match.groups()
    tens, ones = split[0] + "0", split[1]
    products = set()
    for line in completion.splitlines():
        if line.strip().startswith("FINAL:"):
            break
        sides = equation_sides(line.replace(r"\cdot", "*"))
        # A numeric right-hand side is never used. A chained equality can contain
        # another product on the calculation side of its following equals sign.
        for term in sides[:-1]:
            products.update(_products(term))
    tens_products = {p for p in products if tens in p}
    ones_products = {p for p in products if ones in p}
    marks = set()
    if tens_products:
        marks.add("tens")
    if ones_products:
        marks.add("ones")
    if any(t != o for t in tens_products for o in ones_products):
        marks.add("both")
    if all(tuple(sorted((common, part))) in products for part in (tens, ones)):
        marks.add("both_with_original_factor")
    return marks


def double_counted_final(expression, completion, final):
    """Trace a full product added to a partial product and carried into FINAL."""
    match = re.fullmatch(r"([1-9][0-9]) \* ([1-9][0-9]) - ([1-9][0-9])", expression)
    if not match:
        return False
    common, split, subtract = match.groups()
    full = tuple(sorted((common, split)))
    partials = {tuple(sorted((common, part))) for part in (split[0] + "0", split[-1])}
    names = {}
    ends_in_double_count = False
    for sides in working_equations(completion.strip().splitlines()[:-1]):
        for left, result in zip(sides, sides[1:]):
            if not isinstance(result, str) or not isinstance(left, tuple):
                ends_in_double_count = False
                continue
            op, a, b = left
            role = None
            if isinstance(a, str) and isinstance(b, str):
                if op == "Mult":
                    pair = tuple(sorted((a, b)))
                    if pair == full:
                        role = "full"
                    elif pair in partials:
                        role = "partial"
                elif op == "Add" and {names.get(a), names.get(b)} == {"full", "partial"}:
                    role = "double"
                elif op == "Sub" and b == subtract and names.get(a) == "double":
                    role = "double-final"
            ends_in_double_count = role == "double-final" and result == str(final)
            names[result] = role
    return ends_in_double_count


def literal_reward(expression, completion, gold, correct_work_reward=1.1):
    final = parse_answer(completion)
    original = hierarchy(expression, completion, gold, correct_work_reward)
    if final == INVALID:
        return original
    if final == gold:
        # Preserve the T81 correct-final branch, including equivalent written splits.
        return 1.4 if linked_styles(expression, completion, exact_place=True) else original
    if double_counted_final(expression, completion, final):
        return 0.05
    marks = literal_split_marks(expression, completion)
    if "both_with_original_factor" in marks:
        progress = set()
        linked = linked_styles(expression, completion, progress=progress,
                               exact_place=True, split_factor="second")
        if linked:
            return 0.30
        return 0.27 if "added" in progress else 0.24
    if "both" in marks:
        return 0.21
    return min(original, 0.20)
