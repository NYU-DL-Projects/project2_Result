"""Locate written product digits and estimate their value from terminal outcomes only."""
import re
from reward import parse_answer

# Include standalone multiplication and a multiplication term after a written equality.
PRODUCT = re.compile(r"(?:^|=)[ \t]*-?\d+[ \t]*\*[ \t]*-?\d+[ \t]*=[ \t]*-?([0-9]+)", re.M)


def written_product_tokens(text, ids, digit_ids):
    positions = {token:str(i) for i,token in enumerate(digit_ids)}
    actual = [(i,positions[token]) for i,token in enumerate(ids) if token in positions]
    chars = [(i,ch) for i,ch in enumerate(text) if ch in "0123456789"]
    if [d for _,d in actual] != [d for _,d in chars]:
        raise ValueError("Decimal characters must match the generated single-digit tokens")
    index = {ch:tok for (ch,_),(tok,_) in zip(chars,actual)}
    work = text.partition("FINAL:")[0]
    return [index[i] for m in PRODUCT.finditer(work) for i in range(*m.span(1))]


def measure(group, label):
    """Apply independently sampled branch success rates to natural training completions."""
    probe = group.get("probe")
    n = len(group["ids"])
    shifts = [0.]*n
    if not probe:
        return shifts
    rates = [sum(parse_answer(t)==label for t in side)/len(side) for side in probe["texts"]]
    if abs(rates[0]-rates[1]) < .5:
        return shifts
    prior = sum(rates)/2
    prefix, choices = probe["prefix"], probe["choices"]
    col = len(prefix)
    for i,seq in enumerate(group["ids"]):
        if group["eligible"][i] or len(seq)<=col or seq[:col]!=prefix or seq[col] not in choices:
            continue
        shifts[i] = 8.*(rates[choices.index(seq[col])]-prior)
    return shifts
