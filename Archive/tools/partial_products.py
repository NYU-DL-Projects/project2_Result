"""T77 syntax-only split tiers and prose costs. Intermediate outputs are strings."""
from collections import defaultdict
import re
from linked_surface import equation_sides
from reward import INVALID, parse_answer

BONUSES = (0.0, 0.02, 0.07, 0.10)
# The only exempt word is the last line's course-style FINAL marker.
FINAL = re.compile(r"(?i)^\s*FINAL:\s*[+-]?\d{1,6}\s*$")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def prose_words(text):
    lines = text.strip().splitlines()
    if lines and FINAL.fullmatch(lines[-1]):
        lines.pop()
    body = "\n".join(lines)
    for symbol in (r"\times", r"\cdot", r"\div"):
        body = re.sub(re.escape(symbol) + r"(?![^\W\d_])", "*", body)
    return len(WORD.findall(body))


def prose_penalty(words):
    return min(0.55, 0.35 + 0.05*(words-1)) if words else 0.0


def product_terms(tree):
    if isinstance(tree, str):
        return [tree]
    op, left, right = tree
    if op != "Mult":
        return []
    a, b = product_terms(left), product_terms(right)
    return a+b if a and b else []


def split_tier(expression, text):
    match = re.fullmatch(r"(\d\d) \* (\d\d) - (\d\d)", expression)
    if not match:
        return 0
    a, b, _ = match.groups()
    equations = []
    for index, line in enumerate(text.strip().splitlines()):
        sides = equation_sides(line.replace(r"\cdot", "*"))
        if len(sides) == 2 and isinstance(sides[0], tuple) and isinstance(sides[1], str) and sides[1].isdigit():
            equations.append((index, sides[0], sides[1]))
    best = 0
    for common, split in {(a,b), (b,a)}:
        if split.endswith("0"):
            continue
        tens, ones = [], []
        unscaled = defaultdict(set)
        for i, tree, value in equations:
            op, left, right = tree
            if op != "Mult":
                continue
            for factor, part in ((left,right),(right,left)):
                if factor == common and part == split[0]+"0":
                    tens.append((i,value))
                if factor == common and part == split[-1]:
                    ones.append((i,value))
                if part == "10" and isinstance(factor,str) and any(j<i for j in unscaled[factor]):
                    tens.append((i,value))
                if factor == common and part == split[0]:
                    unscaled[value].add(i)
            if sorted(product_terms(tree)) == sorted((common,split[0],"10")):
                tens.append((i,value))
        if tens or ones:
            best = max(best,1)
        for ti, t in tens:
            for oi, o in ones:
                if ti == oi:
                    continue
                best = max(best,2)
                if any(i>max(ti,oi) and op=="Add" and (left,right) in ((t,o),(o,t))
                       for i,(op,left,right),_ in equations):
                    return 3
    return best


def split_credit(expression, text):
    tier = split_tier(expression,text)
    return tier, BONUSES[tier] * (0.25 if parse_answer(text)==INVALID else 1.0)
