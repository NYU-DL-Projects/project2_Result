"""Summarize the T79 corrected-prompt first-line probe using saved generations."""
import math
from collections import Counter, defaultdict
from statistics import mean, median

from frozen_choices import first_type
from place_value import linked_styles
from reward import INVALID, parse_answer


def generation_summary(records, panel, gold, draws):
    rows = [r for r in records if r["expression"] in panel]
    expected = {(q,i) for q in panel for i in range(draws)}
    if len(rows) != len(expected) or {(r["expression"],r["draw"]) for r in rows} != expected:
        raise ValueError("Unexpected expressions or draw indices")
    metrics = Counter()
    per_question = defaultdict(Counter)
    for r in rows:
        q, text = r["expression"], r["completion"]
        if not 1 <= r["tokens"] <= 128 or (not r["finished"] and r["tokens"] != 128):
            raise ValueError("Invalid generation length")
        label = first_type(q, text)
        answer = parse_answer(text)
        exact = answer == gold[q]
        progress = set()
        linked = bool(linked_styles(q,text,progress=progress))
        flags = {label:1, "correct":exact, "both":"both" in progress, "linked":linked,
                 "linked_correct":exact and linked, "split_start_correct":exact and label=="split",
                 "invalid_final":answer==INVALID, "capped":not r["finished"]}
        per_question[q].update(flags)
        metrics.update(flags)
    names = ("direct","split","other_product","no_numeric_product","correct","both","linked","linked_correct",
             "split_start_correct","invalid_final","capped")
    return {"questions":len(panel),"generations":len(rows),"counts":{k:metrics[k] for k in names},
            "questions_with_any":{k:sum(v[k]>0 for v in per_question.values()) for k in names}}


def difference(r, field):
    return r["split"][field] - r["direct"][field]


def choice_summary(records):
    out = {}
    for field in ("first_logp","line_logp","mean_line_logp"):
        margins = [difference(r,field) for r in records]
        if not all(math.isfinite(m) for m in margins):
            raise ValueError("Nonfinite choice likelihood")
        out[field]=dict(split_preferred=sum(m>0 for m in margins),ties=margins.count(0),n=len(margins),
                        mean_split_minus_direct=mean(margins),median_split_minus_direct=median(margins))
    out["two_choice_split_probability_mean"] = mean(1/(1+math.exp(-difference(r,"first_logp"))) for r in records)
    out["vocabulary_split_digit_probability_mean"] = mean(math.exp(r["split"]["first_logp"]) for r in records)
    return out


def compare_choices(before, after):
    if [r["expression"] for r in before] != [r["expression"] for r in after]:
        raise ValueError("Unmatched candidates")
    out = {}
    for field in ("first_logp","line_logp","mean_line_logp"):
        pairs = [(difference(a,field),difference(b,field)) for a,b in zip(before,after,strict=True)]
        shifts = [b-a for a,b in pairs]
        out[field] = dict(mean_change=mean(shifts),median_change=median(shifts),
                          moved_toward_split=sum(x>0 for x in shifts),unchanged=shifts.count(0),
                          crossed_to_split=sum(b>0>=a for a,b in pairs),crossed_away=sum(a>0>=b for a,b in pairs))
    return out
