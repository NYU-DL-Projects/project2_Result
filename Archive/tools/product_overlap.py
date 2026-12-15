"""Relate course expression strings without deriving any arithmetic label or intermediate answer."""
import re

SIMPLE=re.compile(r'([0-9]{2}) \* ([0-9])')
HARD=re.compile(r'([0-9]{2}) \* ([0-9])([0-9]) - [0-9]{2}')

def keys(question):
    match=HARD.fullmatch(question)
    if not match:return set()
    a,t,u=match.groups()
    return {(a,t),(a,u)}

def covered(questions):
    return set().union(*(keys(q) for q in questions))

def features(question,seen):
    m=SIMPLE.fullmatch(question)
    return m is not None and m.groups() in seen

def weights(records,arm):
    if arm not in ('equal','shared') or not records:raise ValueError('Missing groups or unknown arm')
    vals={g['expression']:(3. if arm=='shared' and g['overlap'] else 1.) for g in records}
    total=sum(vals.values());return {q:w/total for q,w in vals.items()}

def gate(records):
    return (len(records)>=24 and sum(r['overlap'] for r in records)>=10
            and sum(not r['overlap'] for r in records)>=10 and
            sum(r['margin']<=3. for r in records)>=6)
