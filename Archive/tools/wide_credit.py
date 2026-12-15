"""Weight independently verified, native digit alternatives by the source distribution."""
import math

def policy_mass(margin):
    p=1./(1.+math.exp(min(abs(margin),60.)))
    return 4.*p*(1.-p)

def question_weights(groups,arm):
    if arm not in ('equal','native') or not groups:raise ValueError('Unknown arm or empty groups')
    raw={r['expression']:(max(.05,policy_mass(r['margin'])) if arm=='native' else 1.) for r in groups}
    total=sum(raw.values());return {key:w/total for key,w in raw.items()}

def passes(active):
    return (len(active)>=20 and sum(r['family']=='product' for r in active)>=6
            and sum(r['family']=='subtraction' for r in active)>=6 and sum(r['miss'] for r in active)>=2
            and sum(policy_mass(r['margin'])>=.5 for r in active)>=5
            and sum(policy_mass(r['margin'])<=.2 for r in active)>=5)

def select(records):
    """Include every greedy miss. Fill the remaining places with low-margin questions, separately by stage."""
    selected={}
    for family in ('product','subtraction'):
        candidates=[r for r in records if r['candidates'].get(family)]
        order=sorted(candidates,key=lambda r:(not r['miss'],r['candidates'][family][0],r['expression']))
        for r in order[:28]:selected.setdefault(r['expression'],[]).append(family)
    return selected
