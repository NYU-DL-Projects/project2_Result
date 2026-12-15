"""Validate proposals from frozen siblings with the current actor and course final labels."""
from collections import Counter
from hashlib import sha256
import json
import torch
from decoder_digit_bank import ending_draws
from explicit_decision_credit import outcome_counts
from group_model import build_adapter,load_model
from group_recipes import TEMPLATES,recipe,template_of
from sibling_credit import gate,proposals
from soft_gate_pilot import adapter_hashes

PARENT='12-07-13-56_D_grpo-reward-sampling-T109-fromT107-protect-decisions'
ACTOR='repair'
def load_predictions(root):
    scores={};sources={}
    for n in range(104,111):
        paths=sorted((root/'evaluations/train').glob(f'*-T{n}-*/*/greedy-fitting/audit.json'))
        if len(paths)!=2:raise RuntimeError(f'Missing matched training replay for T{n}')
        for p in paths:
            arm=p.parents[1].name;run=p.parents[2].name;pr=json.loads(p.read_bytes())
            assert (pr['run'],pr['arm'],pr['fitting'][1])==(run,arm,1484)
            raw=(p.parent/'predictions.jsonl').read_bytes()
            hist={r['expression']:r for r in map(json.loads,raw.splitlines()) if r['panel']=='fitting'}
            key=(run,arm);assert len(hist)==1484
            scores[key]=hist;sources['/'.join(key)]=sha256(raw).hexdigest()
    return scores,sources

def observed_paths(tok,scores,q,label):
    current=scores[(PARENT,ACTOR)][q]
    correct=current['prediction']==label
    distinct={hist[q]['completion'] for k,hist in scores.items() if k!=(PARENT,ACTOR) and (hist[q]['prediction']==label)!=correct}
    a=tok.encode(current['completion'],add_special_tokens=False)
    others=[tok.encode(t,add_special_tokens=False) for t in sorted(distinct)]
    opts=proposals(a,others,eos=tok.eos_token_id);return a,opts

def rank(model,ids,choices):
    x=torch.tensor([ids],device=model.device)
    raw=model(input_ids=x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
    hist=x[0].unique();seen=raw[hist]
    scored=raw.scatter(0,hist,torch.where(seen<0,seen*1.1,seen/1.1))
    return [int((scored>scored[k]).sum())+1 for k in choices]

def screen(adapter,rows,messages,rewards,log):
    root=log.parent.parent;scores,hashes=load_predictions(root)
    current=scores[(PARENT,ACTOR)]
    state=json.loads((root/'configs'/PARENT/'run.json').read_bytes())
    assert adapter_hashes(adapter)==state['fit'][ACTOR]['hashes']
    base,tok=load_model();model,_=build_adapter(base,recipe('T35'),adapter);model.eval()
    assert model.generation_config.repetition_penalty==1.1 and {r['expression'] for r in rows}==set(current)
    # Cap guards by donor disagreement count in fixed expression order, independently of their future continuations.
    guard_list=[]
    for row in rows:
        q=row['expression'];label=int(row['answer'])
        if current[q]['prediction']!=label:continue
        losers=sum(h[q]['prediction']!=label for h in scores.values())
        if losers:guard_list.append((-losers,q))
    guard_set={q for _,q in sorted(guard_list)[:28]}
    totals=Counter();by={t:Counter() for t in TEMPLATES};active=[];guards=[]
    path=log/'common-rollouts.jsonl'
    with torch.inference_mode(),path.open('x') as f:
        for i,row in enumerate(rows):
            q=row['expression'];lab=int(row['answer']);miss=current[q]['prediction']!=lab
            r=dict(expression=q,miss=miss,hard=template_of(q)==TEMPLATES[-1],trials=[],group=None,counts=[])
            draws=0
            if miss or q in guard_set:
                a,options=observed_paths(tok,scores,q,lab)
                prompt=tok.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)
                for j,(pos,x,y) in enumerate(options):
                    prefix=a[:pos];choices=[x,y];rr=rank(model,prompt+prefix,choices);trial=dict(pos=pos,choices=choices,ranks=rr);r['trials'].append(trial)
                    if max(rr)>8:continue
                    seed=1120001+10*i+2*j
                    _,t=ending_draws(model,tok,prompt,prefix,choices,seed,1.1)
                    c=outcome_counts(q,t,lab);trial.update(discovery=t,found=c);draws+=8
                    sign=1 if miss else -1
                    if sign*(c[1]-c[0])<2:continue
                    ids,texts=ending_draws(model,tok,prompt,prefix,choices,seed+1,1.1)
                    c=outcome_counts(q,texts,lab);trial.update(confirmation=texts,checked=c);draws+=8
                    if sign*(c[1]-c[0])>=2:
                        r.update(group=dict(prompt=prompt,prefix=prefix,choices=choices,ids=ids,texts=texts),counts=c)
                        (active if miss else guards).append(r);break
            ok=r['group'] is not None
            st=dict(groups=1,greedy_misses=miss,draws=draws,changed_groups=ok and miss,guards=ok and not miss,
                    hard_repairs=ok and miss and r['hard'],hard_guards=ok and not miss and r['hard'])
            totals.update(st);by[template_of(q)].update(st);f.write(json.dumps(r,allow_nan=False)+'\n')
    return dict(passed=gate(active,guards),counts=dict(totals),by_template={t:dict(c) for t,c in by.items()},replays=hashes,
                rollout_sha256=sha256(path.read_bytes()).hexdigest())
