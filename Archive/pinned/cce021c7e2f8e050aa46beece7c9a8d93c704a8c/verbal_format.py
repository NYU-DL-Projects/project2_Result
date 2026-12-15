"""Text-only format credits for the T48 continuation."""
from collections import Counter
import re

from reward import INVALID, parse_answer


INTEGER = r"[+-]?\d+"
EQUATION = re.compile(rf"\s*({INTEGER})\s*([*+\-])\s*({INTEGER})\s*=\s*({INTEGER})\s*")


def format_level(text):
    """Inspect only the completion. No expression, operand decomposition or labels are available."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return 0
    marker = re.fullmatch(rf"FINAL:\s*({INTEGER})", lines[-1], re.I)
    if not marker:
        return 0
    work = [EQUATION.fullmatch(line.replace("×", "*").replace("−", "-")) for line in lines[:-1]]
    if not work or not all(work):
        return 1
    equations = [line.groups() for line in work]
    if equations[-1][3] != marker[1]:
        return 1
    if len(equations) == 2:
        first, last = equations
        if first[3] in (last[0], last[2]):
            return 3
    if len(equations) == 4:
        first, second, total, last = equations
        shape = [line[1] for line in equations]
        connected = Counter((first[3], second[3])) == Counter((total[0], total[2]))
        if shape == ["*", "*", "+", "-"] and connected and total[3] == last[0]:
            return 4
    return 2


def score_group(gold, texts):
    levels = [format_level(text) for text in texts]
    rewards = []
    for text, level in zip(texts, levels, strict=True):
        parsed = parse_answer(text)
        if parsed == INVALID:
            reward = 0.0
        elif parsed == gold:
            reward = 1.0
        else:
            reward = (0.10, 0.10, 0.15, 0.20, 0.25)[level]
        rewards.append(reward)
    return rewards, {"format_levels": levels, "rewards": rewards}
