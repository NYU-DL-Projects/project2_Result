"""Follow written place-value branches to a final answer without evaluating arithmetic."""
from collections import Counter
import re

from linked_surface import working_equations
from reward import INVALID, parse_answer


def linked_styles(expression, completion, *, progress=None, exact_place=False, split_factor=None):
    final = parse_answer(completion)
    if final == INVALID and progress is None:
        return set()
    match = re.fullmatch(r"([1-9][0-9]) \* ([1-9][0-9]) - ([1-9][0-9])", expression)
    if not match:
        return set()
    first, second, subtrahend = match.groups()
    orientations = {(first, second), (second, first)}
    if split_factor is not None:
        if split_factor not in ("first", "second"):
            raise ValueError("Unknown split orientation")
        orientations = {(first, second)} if split_factor == "second" else {(second, first)}
    def tens_digit(part, split):
        return isinstance(part, str) and bool(re.fullmatch(r"[1-9]", part)) and (not exact_place or part == split[0])
    bindings = {}
    # Each fact is (common factor, role). Numbers on right sides are only names.
    observed = set()
    def facts(term):
        tags = infer(term)
        if progress is not None:
            observed.update(tags)
            for factor, role in tags:
                if (factor, "ones") in observed and any((factor, r) in observed for r in ("tens", "shifted")):
                    progress.add("both")
                if role.startswith("sum-"):
                    progress.add("added")
                if role.startswith("final-"):
                    progress.add("subtracted")
        return tags

    def infer(term):
        if isinstance(term, str):
            return bindings.get(term, set())
        op, left, right = term
        found = set()
        if op == "Mult":
            for factor, part in ((left, right), (right, left)):
                if part == "10":
                    found.update((f, "shifted") for f, role in facts(factor) if role == "digit")
                for common, split in orientations:
                    if factor != common:
                        continue
                    if isinstance(part, str):
                        if re.fullmatch(r"[1-9]0", part) and (not exact_place or part[0] == split[0]):
                            found.add((common, "tens"))
                        if part == split[-1]:
                            found.add((common, "ones"))
                        if tens_digit(part, split):
                            found.add((common, "digit"))
                    elif part[0] == "Mult" and "10" in part[1:] and any(
                        tens_digit(x, split) for x in part[1:]
                    ):
                        found.add((common, "shifted"))
            for pair, third in ((left, right), (right, left)):
                if isinstance(pair, tuple) and pair[0] == "Mult":
                    factors = [*pair[1:], third]
                    for common, split in orientations:
                        remaining = factors.copy()
                        if common in remaining:
                            remaining.remove(common)
                            if "10" in remaining:
                                remaining.remove("10")
                                if tens_digit(remaining[0], split):
                                    found.add((common, "shifted"))
            return found
        if op == "Add":
            if left == right:
                return found
            for tens, ones in ((facts(left), facts(right)), (facts(right), facts(left))):
                found.update((f, "sum-" + role) for f, role in tens
                             if role in {"tens", "shifted"} and (f, "ones") in ones)
        if op == "Sub" and right == subtrahend:
            found.update((f, "final-" + role[4:]) for f, role in facts(left) if role.startswith("sum-"))
        return found

    result = set()
    lines = completion.strip().splitlines()
    if final != INVALID:
        lines = lines[:-1]
    working = [line.replace(r"\cdot", "*") for line in lines]
    for sides in working_equations(working):
        for left, right in zip(sides, sides[1:]):
            tags = facts(left)
            result = set()
            if isinstance(right, str):
                if right == str(final):
                    result = {role[6:] for _, role in tags if role.startswith("final-")}
                # A direct cross-check can restate a previously written split sum.
                # Identical printed totals keep that provenance; differing totals do not.
                if exact_place and left in {("Mult", first, second), ("Mult", second, first)}:
                    tags = tags | {fact for fact in bindings.get(right, ()) if fact[1].startswith("sum-")}
                bindings[right] = tags
            elif right[0] == "Mult" and "10" in right[1:]:
                # (A * d) * 10 = p * 10 = t explicitly names the unscaled product.
                other = right[2] if right[1] == "10" else right[1]
                shifted = {(f, "digit") for f, role in tags if role == "shifted"}
                if isinstance(other, str) and shifted:
                    bindings[other] = shifted
            elif not isinstance(left, str) and left[0] == right[0] == "Add":
                # The writer may show both product terms, then their two output
                # symbols in the same order, then the sum on the next equality.
                if all(isinstance(x, str) for x in right[1:]) and right[1] != right[2]:
                    a, b = (facts(x) for x in left[1:])
                    bindings[right[1]], bindings[right[2]] = a, b
    return result if final != INVALID else set()


def score_draws(records, labels):
    counts = Counter(draws=0, correct=0, linked=0, joint=0, invalid=0, capped=0)
    hits = []
    distinct = set()
    for row in records:
        q, text = row["expression"], row["completion"]
        final = parse_answer(text)
        correct = final == labels[q]
        styles = linked_styles(q, text)
        counts.update(draws=1, correct=correct, linked=bool(styles), joint=bool(styles) and correct,
                      invalid=final == INVALID, capped=not row["finished"])
        if correct and styles:
            hits.append(dict(expression=q, draw=row["draw"], styles=sorted(styles)))
            distinct.add(q)
    return dict(counts=dict(counts), distinct=sorted(distinct), hits=hits)
