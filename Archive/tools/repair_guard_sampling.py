"""Pair changes to missed greedy digits with protection for fragile, already-correct decisions."""
from collections import Counter
from hashlib import sha256
import json
from random import Random
import torch

from adaptive_rollouts import draw
from greedy_decision_bank import greedy_batch
from group_model import build_adapter,load_model
from group_recipes import TEMPLATES,recipe,template_of
from mixed_opening import MixedOpening
from observed_result_branches import choose_observed,observed_shifts
from product_branch_sampling import complete_branches
from reward import parse_answer
from shared_digit_rollouts import token_batches


def anchor_candidates(rows):
    """Select a template-balanced draw budget before seeing any generated answers."""
    rng=Random(10901)
    return {q for shape in TEMPLATES for q in rng.sample(sorted(r['expression'] for r in rows
            if template_of(r['expression'])==shape),60)}


def passed(counts):
    return counts['repairs']>=6 and counts['guards']>=6 and counts['hard_repairs']>=3 and counts['hard_guards']>=2


def audit_group(g, label):
    miss=g['greedy']['prediction']!=label
    hard=template_of(g['expression'])==TEMPLATES[-1]
    active=any(g['branch_shifts'])
    return dict(groups=1,greedy_misses=miss,draws=len(g['texts']),probed=bool(g['probe']),
                changed_groups=active,repairs=active and miss,guards=active and not miss,
                hard_repairs=active and hard and miss,hard_guards=active and hard and not miss,
                positive=sum(v>0 for v in g['branch_shifts']),negative=sum(v<0 for v in g['branch_shifts']))


def screen(adapter,rows,messages,rewards,log):
    base,tok=load_model()
    model,_=build_adapter(base,recipe('T35'),adapter)
    model.eval()
    digits=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
    policy=MixedOpening(tok,strength=2.5)
    anchors=anchor_candidates(rows)
    path=log/'common-rollouts.jsonl'
    totals=Counter();by={t:Counter() for t in TEMPLATES}
    with torch.no_grad(),path.open('x') as out:
        for start in range(0,len(rows),8):
            chunk=rows[start:start+8]
            greedy=list(greedy_batch(model,tok,chunk,messages))
            records=[];indices=[]
            for j,(r,b) in enumerate(zip(chunk,greedy,strict=True)):
                q=r['expression'];miss=b['prediction']!=int(r['answer'])
                records.append(dict(expression=q,greedy=b,anchor_candidate=q in anchors,ids=[],texts=[],
                                    probe=None,branch_shifts=[],behavior_logps=[]))
                if miss or q in anchors:indices.append(j)
            # The initial G8 groups share generation batches. Retries belong only to greedy errors.
            for k in range(0,len(indices),4):
                members=indices[k:k+4]
                initial=draw(model,tok,policy,[chunk[i] for i in members],messages,109000+20*start+k)
                for j,raw in zip(members,initial,strict=True):
                    g=records[j];r=chunk[j];q=g['expression'];label=int(r['answer'])
                    miss=g['greedy']['prediction']!=label
                    g.update(prompt=raw['prompt'],ids=raw['ids'],texts=raw['texts'])
                    for block in range(3 if miss else 1):
                        if block:
                            follow=draw(model,tok,policy,[r],messages,209000+5*(start+j)+block)[0]
                            g['ids'].extend(follow['ids']);g['texts'].extend(follow['texts'])
                        g['probe']=choose_observed(g,label,digits,greedy_ids=g['greedy']['ids'],greedy_wins=not miss)
                        if g['probe']:break
                    if g['probe']:
                        g['probe']['texts']=complete_branches(model,tok,g['prompt'],g['probe'],309000+start+j)
                    g['branch_shifts']=observed_shifts(g,label)
                    if any(g['branch_shifts']):
                        for _,_,mask,lp in token_batches(model,tok,policy,g):
                            g['behavior_logps'].extend(v[m].tolist() for v,m in zip(lp,mask))
            for g,r in zip(records,chunk,strict=True):
                c=audit_group(g,int(r['answer']));totals.update(c);by[template_of(g['expression'])].update(c)
                out.write(json.dumps(g,allow_nan=False)+'\n')
            out.flush()
            if start%96==0:print('Confirmed repairs and guards',dict(totals),flush=True)
    return dict(passed=passed(totals),counts=dict(totals),by_template={t:dict(cs) for t,cs in by.items()},
                rollout_sha256=sha256(path.read_bytes()).hexdigest())
