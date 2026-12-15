"""Paired training draws for ordinary and digit-only exploration on the same questions."""
from collections import Counter
from random import Random
import json
from group_recipes import TEMPLATES, template_of
from mixed_opening import MixedOpening
from odds_screen import sample_groups
from place_value import linked_styles
from reward import parse_answer
from later_digit_sampler import ResultDigits
from written_digit_forks import result_digits


def later_contrast(q, texts, label):
    branches = {}
    for text in texts:
        if not linked_styles(q, text, exact_place=True, split_factor="second"):
            continue
        hit = parse_answer(text) == label
        for prefix, token in result_digits(text).values():
            if prefix.count("=") not in (3, 4):
                continue
            by_digit = branches.setdefault(prefix, {})
            by_digit.setdefault(token, []).append(hit)
    for choices in branches.values():
        if len(choices) < 2:
            continue
        rates = [sum(hits) / len(hits) for hits in choices.values()]
        if max(rates) - min(rates) >= 0.5:
            return True
    return False


def observed(q, texts, label):
    linked = [bool(linked_styles(q,t,exact_place=True,split_factor="second")) for t in texts]
    exact = [parse_answer(t)==label for t in texts]
    return dict(contrast=later_contrast(q,texts,label), linked=sum(linked),
                correct=sum(exact), correct_linked=sum(ok and li for ok, li in zip(exact, linked)),
                covered=any(ok and li for ok, li in zip(exact, linked)))


def screen_pair(adapter, rows, messages, rewards, log, history, *, alternative=ResultDigits,
                require_rescue=False):
    eligible = [r for r in rows if template_of(r["expression"])==TEMPLATES[-1]
                and not r["expression"].split()[2].endswith("0")]
    rng = Random(9302)
    sample = rng.sample([r for r in eligible if r["expression"] in history],16)
    sample += rng.sample([r for r in eligible if r["expression"] not in history],16)
    rng.shuffle(sample)
    # Identical prompts, checkpoint, seed and per-batch RNG restarts for both samples.
    base = sample_groups(adapter,sample,messages,rewards,log / "frozen-reference.jsonl",
                         policy_type=MixedOpening,batch_seed=9303)
    warm = sample_groups(adapter,sample,messages,rewards,log / "frozen-screen.jsonl",
                         policy_type=alternative,batch_seed=9303)
    g0 = [json.loads(s) for s in (log / "frozen-reference.jsonl").read_bytes().splitlines()]
    g1 = [json.loads(s) for s in (log / "frozen-screen.jsonl").read_bytes().splitlines()]
    a,b,pair = Counter(),Counter(),Counter()
    rescued_questions = 0
    for row,x,y in zip(sample,g0,g1,strict=True):
        q = row["expression"]
        if x["expression"]!=q or y["expression"]!=q:
            raise ValueError("Paired training expressions changed")
        before=observed(q,x["texts"],int(row["answer"]))
        after=observed(q,y["texts"],int(row["answer"]))
        a.update(before);b.update(after)
        pair.update(gained=after["contrast"] and not before["contrast"],
                    lost=before["contrast"] and not after["contrast"])
        if require_rescue:
            rescued_questions += any(
                slot % 4 >= 2 and parse_answer(old) != int(row["answer"])
                and parse_answer(new) == int(row["answer"])
                and linked_styles(q, new, exact_place=True, split_factor="second")
                for slot, (old, new) in enumerate(zip(x["texts"], y["texts"], strict=True))
            )
    warm.update(ordinary_screen=base, ordinary=dict(a), warmer=dict(b), comparison=dict(pair),
                passed=b["contrast"]>=8 and pair["gained"]-pair["lost"]>=3
                and b["covered"]>=28 and b["linked"]>=.90*a["linked"]
                and warm["exact_priority_violations"]==base["exact_priority_violations"]==0)
    if require_rescue:
        warm["rescued_questions"] = rescued_questions
        warm["passed"] = warm["passed"] and rescued_questions >= 1
    return warm
