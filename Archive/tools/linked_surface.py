"""Detect a model-written pair of multiplications, addition and subtraction by syntax."""
import re
from fresh_hierarchy import syntax
from reward import INVALID, parse_answer


def _product_sum(term):
    return (isinstance(term, tuple) and term[0] == 'Add'
            and all(isinstance(part, tuple) and part[0] == 'Mult' for part in term[1:]))


def equation_sides(line, *, previous=None):
    """Read one standalone math line. A leading equals needs an adjacent left side."""
    line = line.strip().replace('×', '*').replace('−', '-').replace(r'\times', '*')
    for opening, closing in ((r'\(', r'\)'), (r'\[', r'\]'), ('$$', '$$'), ('$', '$'), ('`','`')):
        if line.startswith(opening) and line.endswith(closing):
            line = line[len(opening):-len(closing)].strip()
            break
    if not re.fullmatch(r'[0-9+*()=\t -]+', line):
        return []
    parts = line.split('=')
    continuation = parts[0].strip() == ''
    if continuation and previous is None:
        return []
    try:
        sides = [syntax(side) for side in (parts[1:] if continuation else parts)]
    except (SyntaxError, ValueError, RecursionError):
        return []
    if continuation:
        return [previous, *sides]
    if len(sides) == 1 and not _product_sum(sides[0]):
        return []
    return sides


def working_equations(lines):
    """Carry a written sum of products into a numeric addition on the very next line."""
    previous = None
    for line in lines:
        sides = equation_sides(line, previous=previous)
        if sides and _product_sum(previous):
            first = sides[0]
            if (isinstance(first, tuple) and first[0] == 'Add'
                    and all(isinstance(value, str) for value in first[1:])):
                sides.insert(0, previous)
        previous = sides[-1] if sides else None
        if sides:
            yield sides


def written_chain(expression, text, *, require_ones_digit=True):
    """Recognize two linked products, their sum and the final subtraction.

    By default one product must use the last digit of the factor being split
    as a complete operand. Intermediate values act as symbols throughout.
    """
    try:
        orig = syntax(expression)
    except (SyntaxError, ValueError, RecursionError):
        return False
    if not isinstance(orig, tuple) or orig[0] != 'Sub':
        return False
    product, subtrahend = orig[1:]
    if not isinstance(product, tuple) or product[0] != 'Mult':
        return False
    a, b = product[1:]
    if not all(isinstance(x, str) and re.fullmatch(r'[1-9][0-9]', x) for x in (a, b, subtrahend)):
        return False
    answer = parse_answer(text)
    lines = text.strip().splitlines()
    if answer == INVALID or not lines or not re.fullmatch(r'FINAL:\s*[-+]?\d+', lines[-1].strip()):
        return False

    bindings = {}
    totals = set()

    def origins(term):
        if isinstance(term, str):
            return bindings.get(term, set())
        if term[0] != 'Mult':
            return set()
        left, right = term[1:]
        if not isinstance(left, str) or not isinstance(right, str):
            return set()
        result = set()
        for factor, other in ((left, right), (right, left)):
            if factor in (a, b) and other != (b if factor == a else a):
                result.add((factor, other))
        return result

    def is_linked_sum(term):
        if not isinstance(term, tuple) or term[0] != 'Add' or term[1] == term[2]:
            return False
        for factor, first_part in origins(term[1]):
            split_factor = b if factor == a else a
            for other_factor, second_part in origins(term[2]):
                if factor == other_factor and first_part != second_part:
                    if not require_ones_digit or split_factor[-1] in (first_part, second_part):
                        return True
        return False

    ended_with_subtraction = False
    for sides in working_equations(lines[:-1]):
        for before, after in zip(sides, sides[1:]):
            ended_with_subtraction = (
                isinstance(before, tuple) and before[0] == 'Sub' and before[2] == subtrahend
                and (before[1] in totals or is_linked_sum(before[1])) and after == str(answer)
            )
            combined = is_linked_sum(before)
            if isinstance(after, str):
                source = origins(before)
                bindings.pop(after, None)
                totals.discard(after)
                if combined:
                    totals.add(after)
                elif source:
                    bindings[after] = source
            elif combined and after[0] == 'Add' and all(isinstance(term, str) for term in after[1:]):
                assigned = [(value, origins(term)) for value, term in zip(after[1:], before[1:])]
                for value, source in assigned:
                    bindings.pop(value, None)
                    totals.discard(value)
                    if after[1] != after[2] and source:
                        bindings[value] = source
    return ended_with_subtraction
