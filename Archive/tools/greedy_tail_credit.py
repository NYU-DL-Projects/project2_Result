"""Use final-outcome changes to credit later written digits of a linked split."""
import re

from place_value import linked_styles
from reward import parse_answer
from written_digit_forks import position_weights, result_digits
from pooled_split_credit import combined_terms


RESULT_LINE = re.compile(r"\s*-?\d+\s*[+−-]\s*-?\d+\s*=\s*-?\d*\Z")


def late_digit_ordinals(text):
    return [i for i,(prefix,_) in result_digits(text).items()
            if RESULT_LINE.fullmatch(prefix.rsplit("\n",1)[-1])]


def late_choices(question, texts, gold, greedy_hit):
    """The only reference from the frozen checkpoint is its final-answer hit or miss."""
    if len(texts) != 8:
        raise ValueError("Expected eight completions of one original training question")
    shifts = [0.] * 8
    slots = [[] for _ in texts]
    if greedy_hit is None:
        return shifts, slots
    for i,text in enumerate(texts):
        hit = parse_answer(text) == gold
        if hit == greedy_hit or not linked_styles(question,text,exact_place=True,split_factor="second"):
            continue
        # Select written RHS digits of a binary addition or subtraction by syntax.
        # The prefix is the model's own current draw. No numeric expression is evaluated.
        slots[i] = late_digit_ordinals(text)
        if slots[i]:
            shifts[i] = float(int(hit)-int(greedy_hit))
    return shifts,slots


def tail_weights(question,texts,gold,ids,suffix_mask,digit_ids,*,greedy_hits,audit,apply,select_positions=None):
    import torch
    base,base_w = position_weights(question,texts,gold,ids,suffix_mask,digit_ids,concentrate=True)
    extra,slots = late_choices(question,texts,gold,greedy_hits.get(question))
    if select_positions is not None:
        slots = [select_positions(text,pos) or pos for text,pos in zip(texts,slots,strict=True)]
    ws = torch.zeros_like(base_w)
    for i,pos in enumerate(slots):
        if not pos:
            continue
        indices = suffix_mask[i].nonzero().flatten()
        digits = [int(c) for c in texts[i].partition("=")[2] if c in "0123456789"]
        if not torch.equal(ids[i,indices],digit_ids[digit_ids.new_tensor(digits)]):
            raise ValueError("Sampled digits differ from decoded text")
        ws[i,indices[pos]] = 8. / len(pos)
    if any(extra):
        audit.setdefault("greedy_flips",[]).append(dict(expression=question,shifts=extra,positions=slots,
                new_positions=int((ws.ne(0)&base_w.eq(0)).sum())))
    if not apply:
        return base,base_w
    ds,w = combined_terms(base_w.new_tensor(base),base_w,extra,ws)
    return ds.tolist(),w
