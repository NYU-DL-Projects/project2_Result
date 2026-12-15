"""T83 rewards for stopping after the operation in a one-operation question."""
from fresh_hierarchy import syntax
from group_recipes import TEMPLATES, template_of
from linked_surface import equation_sides
from literal_split import literal_reward
from reward import INVALID, parse_answer
from soft_gate_pilot import equation_steps


def stop_pattern(expression, text):
    """Compare the written equation and final integer purely as tokens."""
    if template_of(expression) not in TEMPLATES[:3]:
        return None
    answer = parse_answer(text)
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if answer == INVALID or len(lines) < 2:
        return None
    first = equation_sides(lines[0])
    if len(first) != 2 or not isinstance(first[1], str):
        return None
    original = syntax(expression)
    accepted = [original]
    if original[0] in ("Add", "Mult"):
        accepted.append((original[0], original[2], original[1]))
    if first[0] not in accepted:
        return None
    if len(lines) == 2 and first[1] == str(answer):
        return "stopped"
    if first[1] != str(answer) and any(equation_sides(line) for line in lines[1:-1]):
        return "continued"
    return None


def control_reward(expression, text, gold, correct_work_reward=1.1):
    if template_of(expression) == TEMPLATES[-1]:
        return literal_reward(expression, text, gold, correct_work_reward)
    parsed = parse_answer(text)
    if parsed == INVALID:
        return 0.0
    if parsed != gold:
        return 0.10
    return correct_work_reward if 1 <= equation_steps(text.strip().splitlines()[:-1]) <= 4 else 1.0


def stop_reward(expression, text, gold, correct_work_reward=1.1):
    base = control_reward(expression, text, gold, correct_work_reward)
    mark = stop_pattern(expression, text)
    if mark == "stopped":
        return 1.20 if parse_answer(text) == gold else 0.20
    if mark == "continued" and parse_answer(text) != gold:
        return 0.02
    return base
