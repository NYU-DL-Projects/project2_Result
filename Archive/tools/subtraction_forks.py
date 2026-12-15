"""Redirect existing token credit using only the supplied final-answer label."""
import re

from reward import parse_answer
from written_digit_forks import fork_positions, result_digits


# Anchor to the last standalone working line. The complete literal prefix from
# the start of the response is retained, including all copied intermediate text.
FINAL_SUBTRACTION = re.compile(
    r"(?m)^[ \t]*-?[0-9]+[ \t]*-[ \t]*-?[0-9]+[ \t]*=[ \t]*-?([0-9]+)"
    r"[ \t]*\r?\n[ \t]*FINAL:[ \t]*-?[0-9]+[ \t\r\n]*\Z"
)


def subtraction_forks(question, texts, label):
    """Return parent positions and their matched, equal-mass treatment positions."""
    delta, _, ordinary = fork_positions(question, texts, label, group_size=len(texts))
    alternatives = {}
    choices = []
    for text, positions in zip(texts, ordinary, strict=True):
        match = FINAL_SUBTRACTION.search(text) if positions else None
        row = {}
        if match:
            for ordinal, (prefix, digit) in result_digits(text).items():
                if ordinal in positions and match.start(1) <= len(prefix) < match.end(1):
                    row[ordinal] = (prefix, digit)
                    hit = parse_answer(text) == label
                    alternatives.setdefault(prefix, set()).add((digit, hit))
        choices.append(row)

    focused = []
    eligible = []
    for text, row, original in zip(texts, choices, ordinary, strict=True):
        hit = parse_answer(text) == label
        forks = [i for i, (prefix, digit) in row.items()
                 if any(other != digit and outcome != hit for other, outcome in alternatives[prefix])]
        eligible.append(bool(forks))
        focused.append([min(forks)] if forks else original)
    return delta, ordinary, focused, eligible
