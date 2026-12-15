"""Calibrate terminal-reward credit to the greedy decoder's treatment of repeated tokens."""
from statistics import mean


def processed_pair(values, choices, history, penalty):
    seen=set(history)
    return [value if token not in seen else (value / penalty if value>=0 else value*penalty)
            for value,token in zip(values,choices,strict=True)]


def suppression(raw,processed):
    return (raw[1]-raw[0])-(processed[1]-processed[0])


def mass_by_question(records,arm):
    if arm not in ('equal','weighted') or not records:
        raise ValueError('Two matched branch allocations and a nonempty bank are required')
    raw={g['expression']:(1.+min(2.,max(0.,g['measurement']['suppression'])) if arm=='weighted' else 1.)
         for g in records}
    total=sum(raw.values())
    return {q:v/total for q,v in raw.items()}


def gate(active):
    return (len(active)>=6 and sum(r['measurement']['suppression']>=1 for r in active)>=4
            and sum(r['measurement']['suppression']<1 for r in active)>=2)
