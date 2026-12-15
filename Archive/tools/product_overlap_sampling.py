"""Compare policy-proposed digits only on original single-operation questions with their own final labels."""
from collections import Counter
from hashlib import sha256
import json
import torch
from decoder_digit_bank import ending_draws
from explicit_decision_sampling import eligible_positions
from explicit_decision_credit import outcome_counts
from group_model import build_adapter,load_model
from group_recipes import TEMPLATES,recipe,template_of
from product_overlap import SIMPLE,covered,features,gate
from soft_gate_pilot import adapter_hashes

REFERENCE='12-07-13-56_D_grpo-reward-sampling-T109-fromT107-protect-decisions'

def most_uncertain(model,prompt,greedy,digits):
    ids=greedy['ids'];sites=eligible_positions(ids,greedy['text'],digits)
    if not sites:return None
    batch=torch.tensor([prompt+ids[:-1]],device=model.device)
    logits=model(input_ids=batch,use_cache=False,logits_to_keep=len(ids)).logits[0].float()
    options=[]
    for col,_ in sites:
        ctx=set(prompt+ids[:col]);r=logits[col,digits].tolist()
        vals=[v if token not in ctx else (v*1.1 if v<0 else v/1.1) for token,v in zip(digits,r)]
        i=digits.index(ids[col]);k=max((j for j in range(10) if j!=i),key=vals.__getitem__)
        if vals[i]<vals[k]-.03:continue
        options.append((max(0.,vals[i]-vals[k]),col,[ids[col],digits[k]]))
    return min(options,key=lambda v:(v[0],v[1])) if options else None

def sorted_groups(records):
    return {r['expression'] for tag in (False,True)
            for r in sorted((v for v in records if v['overlap']==tag and v['candidate'] is not None),
                            key=lambda v:(v['candidate'][0],v['expression']))[:24]}

def screen(adapter,rows,messages,rewards,log):
    root=log.parent.parent
    source=root/'logs'/REFERENCE/'common-rollouts.jsonl';raw=source.read_bytes()
    old_state=json.loads((root/'configs'/REFERENCE/'run.json').read_bytes())
    assert sha256(raw).hexdigest()==old_state['reward_screen']['rollout_sha256'] and adapter_hashes(adapter)==old_state['source_hashes']
    prior={r['expression']:r for r in map(json.loads,raw.splitlines())}
    seen=covered(r['expression'] for r in rows)
    base,tok=load_model();model,_=build_adapter(base,recipe('T35'),adapter);model.eval()
    digits=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
    assert model.generation_config.repetition_penalty==1.1
    records=[]
    with torch.inference_mode():
        for row in rows:
            q=row['expression'];g=dict(expression=q,overlap=features(q,seen),candidate=None,group=None,counts=[])
            if SIMPLE.fullmatch(q):
                prompt=tok.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)
                g['candidate']=most_uncertain(model,prompt,prior[q]['greedy'],digits)
            records.append(g)
        selected=sorted_groups(records); totals=Counter();by={t:Counter() for t in TEMPLATES};active=[]
        dst=log/'common-rollouts.jsonl'
        with dst.open('x') as f:
            for i,(r,row) in enumerate(zip(records,rows,strict=True)):
                q=r['expression'];label=int(row['answer']);draws=0
                if q in selected:
                    margin,col,choices=r['candidate'];r['margin']=margin
                    prefix=prior[q]['greedy']['ids'][:col];prompt=tok.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)
                    _,texts=ending_draws(model,tok,prompt,prefix,choices,1130001+2*i,1.1)
                    discovery=outcome_counts(q,texts,label);r.update(discovery=texts,found=discovery);draws+=8
                    if abs(discovery[0]-discovery[1])>=2:
                        ids,texts=ending_draws(model,tok,prompt,prefix,choices,1130002+2*i,1.1);draws+=8
                        counts=outcome_counts(q,texts,label);r.update(confirmation=texts,checked=counts)
                        delta=counts[0]-counts[1]
                        if abs(delta)>=2 and delta*(discovery[0]-discovery[1])>0:
                            r.update(group=dict(prompt=prompt,prefix=prefix,choices=choices,ids=ids,texts=texts),counts=counts)
                            active.append(r)
                ok=r['group'] is not None
                st=dict(groups=1,simple=bool(SIMPLE.fullmatch(q)),offered=q in selected,draws=draws,changed_groups=ok,
                        related=ok and r['overlap'],unrelated=ok and not r['overlap'],close=ok and r['margin']<=3.)
                totals.update(st);by[template_of(q)].update(st);f.write(json.dumps(r,allow_nan=False)+'\n')
    return dict(passed=gate(active),counts=dict(totals),by_template={t:dict(c) for t,c in by.items()},
                source_rollout_sha256=sha256(raw).hexdigest(),rollout_sha256=sha256(dst.read_bytes()).hexdigest())
