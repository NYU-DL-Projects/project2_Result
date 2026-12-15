"""T48 uses surface equations and the provided final label. Never evaluate a worked step."""
import re

INTEGER = r"-?(?:0|[1-9][0-9]*)"
EQUATION = re.compile(rf"({INTEGER})([+*-])({INTEGER})=({INTEGER})")
FINAL = re.compile(rf"FINAL:\s*({INTEGER})")


def trace_level(expression, completion):
    """0 unconnected, 1 compact substitution, 2 explicitly connected equations."""
    lines = [line.strip() for line in completion.strip().splitlines() if line.strip()]
    if len(lines) < 2 or not (final := FINAL.fullmatch(lines[-1])):
        return 0
    answer = final[1]
    expr = expression.replace(" ", "")
    if match := re.fullmatch(r"(\d+)\+(\d+)\*(\d+)", expr):
        other, a, b = match.groups()
        first, follow = (a, "*", b), lambda v: (other, "+", v)
    elif match := re.fullmatch(r"\((\d+)-(\d+)\)\*(\d+)", expr):
        a, b, other = match.groups()
        first, follow = (a, "-", b), lambda v: (v, "*", other)
    elif match := re.fullmatch(r"(\d+)\*(\d+)-(\d+)", expr):
        a, b, other = match.groups()
        first, follow = (a, "*", b), lambda v: (v, "-", other)
    else:
        return 0
    work = [line.replace(" ", "") for line in lines[:-1]]
    if len(work) == 1:
        parts = work[0].split("=")
        if len(parts) == 3 and parts[0] == expr and parts[2] == answer:
            for value in re.findall(r"-?\d+", parts[1]) + re.findall(r"\d+", parts[1]):
                if "".join(follow(value)) == parts[1]:
                    return 1
        return 0
    equations = [EQUATION.fullmatch(line) for line in work]
    if any(e is None for e in equations):
        return 0
    rows = [e.groups() for e in equations]
    if len(rows) == 2 and rows[0][:3] == first and rows[1] == (*follow(rows[0][3]), answer):
        return 2
    if len(rows) == 4 and first[1] == "*" and expr.endswith("-" + other) and len(b) == 2:
        p, q, total, last = rows
        return 2 if (p[:3] == (a, "*", b[0] + "0") and q[:3] == (a, "*", b[1])
                     and total[:3] == (p[3], "+", q[3]) and last == (*follow(total[3]), answer)) else 0
    return 0


def score_group(arm, expression, gold, texts):
    from reward import INVALID, parse_answer
    scores, levels = [], []
    for text in texts:
        prediction = parse_answer(text)
        level = trace_level(expression, text)
        levels.append(level)
        if prediction == INVALID:
            scores.append(0.0)
        elif prediction == gold:
            scores.append(1.0)
        else:
            scores.append((0.10, 0.15, 0.20)[level] if arm == "chain-structure" else 0.10)
    return scores, {"surface_levels": levels, "rewards": scores}
