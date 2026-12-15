"""Weight only digits the model sampled in its own equation results, using terminal success."""
from collections import defaultdict
import re

from group_recipes import TEMPLATES, template_of
from place_value import linked_styles
from reward import parse_answer


def result_digits(text):
    """Map digit ordinals after the first '=' to literal result prefixes and sampled choices."""
    start = text.find("=")
    if start < 0:
        return {}
    end = text.find("FINAL:", start)
    end = len(text) if end == -1 else end
    result = {}
    # Qwen emits a standalone token for each decimal digit. Count every digit after
    # the first equals so these indices also account for later, copied operands.
    for match in re.finditer(r"= *-?([0-9]+)", text[start:end]):
        first = start + match.start(1)
        ordinal = sum(c in "0123456789" for c in text[start:first])
        for offset, digit in enumerate(match[1]):
            result[ordinal + offset] = (text[:first + offset], digit)
    return result


def fork_positions(question, texts, label, *, group_size=8):
    """Find disagreements on identical written prefixes before using any final-answer label."""
    if group_size not in (8, 16) or len(texts) != group_size:
        raise ValueError("Unexpected number of completions for one training expression")
    empty = [0.] * group_size, [[] for _ in texts], [[] for _ in texts]
    if template_of(question) != TEMPLATES[-1] or question.split()[2].endswith("0"):
        return empty
    digits = [result_digits(text) if linked_styles(question, text, exact_place=True, split_factor="second")
              else {} for text in texts]
    alternatives = defaultdict(set)
    for row in digits:
        for prefix, digit in row.values():
            alternatives[prefix].add(digit)
    forks = [[ordinal for ordinal, (prefix, _) in row.items() if len(alternatives[prefix]) > 1]
             for row in digits]
    hits = {i: int(parse_answer(texts[i]) == label) for i, choices in enumerate(forks) if choices}
    if len(set(hits.values())) != 2:
        return empty
    baseline = sum(hits.values()) / len(hits)
    deltas = [2.0 * (hits[i] - baseline) if i in hits else 0. for i in range(group_size)]
    return deltas, [list(row) if forks[i] else [] for i, row in enumerate(digits)], forks


def position_weights(question, texts, label, ids, suffix_mask, digit_ids, *, concentrate):
    """Both arms distribute eight units of token weight per credited completion."""
    import torch
    delta, diffuse, forks = fork_positions(question, texts, label)
    weights = torch.zeros_like(suffix_mask, dtype=torch.float32)
    for i, ordinals in enumerate(forks if concentrate else diffuse):
        if not ordinals:
            continue
        token_positions = suffix_mask[i].nonzero().flatten()
        raw = texts[i].partition("=")[2]
        expected = [int(c) for c in raw if c in "0123456789"]
        if len(expected) != len(token_positions):
            raise ValueError("Text and token digit lengths differ")
        if not torch.equal(ids[i, token_positions], digit_ids[digit_ids.new_tensor(expected)]):
            raise ValueError("The decoded digit sequence differs from the policy tokens")
        weights[i, token_positions[ordinals]] = 8.0 / len(ordinals)
    return delta, weights
