"""Terminal outcomes and exact text links for branches proposed by the policy itself."""
from group_recipes import TEMPLATES, template_of
from place_value import linked_styles
from reward import parse_answer


def hit(question, text, label):
    return parse_answer(text)==label and (
        template_of(question)!=TEMPLATES[-1] or bool(linked_styles(question,text,exact_place=True)))


def outcome_counts(question, paired_texts, label):
    if len(paired_texts)!=2 or any(len(side)!=4 for side in paired_texts):
        raise ValueError("Expected two branches with four independent completions per branch")
    return [sum(hit(question,t,label) for t in side) for side in paired_texts]


def qualifies(counts):
    return counts[1]-counts[0]>=2


def sites_from_logits(tokens, sites, odds, digit_ids):
    """Choose up to three different generated equation results, without a numerical target."""
    by_equation={}
    for (position,line),distribution in zip(sites,odds,strict=True):
        raw=tokens[position]
        other=sorted(((float(p),i) for i,p in enumerate(distribution) if digit_ids[i]!=raw),reverse=True)
        # Distinguish genuine digit alternatives from numerical underflow.
        candidates=[digit_ids[i] for p,i in other[:2] if p>=1e-5]
        if not candidates:
            continue
        rank=(-other[0][0],position)
        item=(rank,dict(position=position,alternatives=candidates,probabilities=[p for p,i in other[:2] if p>=1e-5]))
        if line not in by_equation or rank<by_equation[line][0]:
            by_equation[line]=item
    return [v for _,v in sorted(by_equation.values(),key=lambda item:item[0])[:3]]


def finish_advantages(question,paired_texts,label):
    indicators=[int(hit(question,t,label)) for side in paired_texts for t in side]
    mean=sum(indicators)/len(indicators)
    return [v-mean for v in indicators]
