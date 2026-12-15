"""Identify model-proposed disagreements and give credit only after fresh terminal-outcome comparisons."""
from collections import Counter

def fork(a,b,eos):
    aa=a+[eos];bb=b+[eos]
    for i,(x,y) in enumerate(zip(aa,bb)):
        if x!=y and i<126 and x!=eos and y!=eos:
            return (i,x,y)
        if x!=y:break
    return None

def proposals(actor,others,*,eos):
    options=Counter()
    for alt in others:
        f=fork(actor,alt,eos)
        if f:options[f]+=1
    return sorted(options,key=lambda f:(-options[f],f[0],f[2]))[:3]

def gate(active,guards):
    return (len(active)>=5 and sum(r['hard'] for r in active)>=3 and len(guards)>=8
            and sum(r['hard'] for r in guards)>=3)

def forward_kl(base_logp,current_logp):
    return (base_logp.exp()*(base_logp-current_logp)).sum()
