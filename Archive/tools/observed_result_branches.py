"""Find digit forks in the model's own written arithmetic using final labels."""
from collections import defaultdict
import re

from reward import parse_answer
from written_digit_forks import result_digits

OPERATION = re.compile(r"([*+-])[ \t]*-?[0-9]+[ \t]*=[ \t]*-?[0-9]*$")


def choose_observed(group, label, digit_ids, *, greedy_ids=None, greedy_wins=False):
    hits = [parse_answer(text) == label for text in group["texts"]]
    if not any(hits) or all(hits):
        return None
    token_nums = {token: str(i) for i, token in enumerate(digit_ids)}
    by_prefix = defaultdict(lambda: defaultdict(list))
    operators = {}
    for i, (text, ids) in enumerate(zip(group["texts"], group["ids"], strict=True)):
        digits = [(j, token_nums[k]) for j, k in enumerate(ids) if k in token_nums]
        offsets = [j for j, ch in enumerate(text) if ch in "0123456789"]
        if [text[j] for j in offsets] != [ch for _, ch in digits]:
            raise ValueError("Written and generated digits do not align")
        positions = {c: token for c, (token, _) in zip(offsets, digits, strict=True)}
        for prefix, _ in result_digits(text).values():
            match = OPERATION.search(prefix)
            if match:
                col = positions[len(prefix)]
                k = tuple(ids[:col])
                by_prefix[k][ids[col]].append(i)
                operators[k] = match[1]
    candidates = []
    for prefix, branches in by_prefix.items():
        for i, (a, indices) in enumerate(sorted(branches.items())):
            a_rate = sum(hits[j] for j in indices) / len(indices)
            for b, rivals in sorted(branches.items())[i+1:]:
                b_rate = sum(hits[j] for j in rivals) / len(rivals)
                gap = abs(a_rate - b_rate)
                if gap < .5:
                    continue
                if greedy_ids is not None:
                    winning, losing = ((a,b) if a_rate>b_rate else (b,a))
                    target = winning if greedy_wins else losing
                    if tuple(greedy_ids[:len(prefix)+1]) != prefix+(target,):
                        continue
                better, other = (indices, rivals) if a_rate > b_rate else (rivals, indices)
                # Prioritize genuinely competing choices. Break ties by earliest written fork.
                rank=(len(better)>len(other), len(prefix), -min(len(indices),len(rivals)), -gap, prefix,a,b)
                record=dict(prefix=list(prefix),choices=[a,b],natural_counts=[len(indices),len(rivals)],
                            natural_rates=[a_rate,b_rate],operator=operators[prefix])
                candidates.append((rank,record))
    return min(candidates,key=lambda pair:pair[0])[1] if candidates else None


def observed_shifts(group, label):
    probe = group.get("probe")
    shifts = [0.] * len(group["ids"])
    if not probe:
        return shifts
    rates = [sum(parse_answer(text)==label for text in side)/len(side) for side in probe["texts"]]
    gap = rates[0]-rates[1]
    if abs(gap)<.5 or gap*(probe["natural_rates"][0]-probe["natural_rates"][1])<=0:
        return shifts
    prefix, choices = probe["prefix"], probe["choices"]
    for i, ids in enumerate(group["ids"]):
        col = len(prefix)
        if ids[:col]==prefix and len(ids)>col and ids[col] in choices:
            shifts[i] = (4*gap if ids[col]==choices[0] else -4*gap)
    return shifts
