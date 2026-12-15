"""Screen generated multiplication and subtraction digit choices across the full fitting hard template."""
from collections import Counter
from hashlib import sha256
import json
import torch
from decoder_digit_bank import ending_draws
from explicit_decision_credit import outcome_counts
from explicit_decision_sampling import eligible_positions
from group_model import load_model,build_adapter
from group_recipes import recipe,TEMPLATES,template_of
from soft_gate_pilot import adapter_hashes
from reward import parse_answer
from wide_credit import select,passes,policy_mass

def stage_candidates(model,prompt,greedy,tok,digits):
    ids=greedy['ids'];sites=eligible_positions(ids,greedy['text'],digits)
    if not sites:return {}
    full=torch.tensor([prompt+ids[:-1]],device=model.device)
    logits=model(input_ids=full,logits_to_keep=len(ids),use_cache=False).logits[0].float()
    found={}
    from observed_result_branches import OPERATION
    for col,_ in sites:
        prefix=tok.decode(ids[:col],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        m=OPERATION.search(prefix)
        if not m or m[1] not in ('*','-'):continue
        fam='product' if m[1]=='*' else 'subtraction'
        ctx=set(prompt+ids[:col]);x=logits[col,digits].tolist()
        corrected=[z if t not in ctx else (z*1.1 if z<0 else z/1.1) for t,z in zip(digits,x)]
        idx=digits.index(ids[col]);rival=max((j for j in range(10) if j!=idx),key=corrected.__getitem__)
        gap=corrected[idx]-corrected[rival]
        if gap<-.03:continue
        item=[max(gap,0.),col,[ids[col],digits[rival]]]
        if fam not in found or item[:2]<found[fam][:2]:found[fam]=item
    return found

def greedy_ends(model,tok,prompt,prefix,choices):
    ids=torch.tensor([prompt+prefix+[c] for c in choices],device=model.device)
    result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=127-len(prefix),
                          do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id)
    return tok.batch_decode(result[:,len(prompt):],skip_special_tokens=True,clean_up_tokenization_spaces=False)

def collect(adapter,rows,messages,rewards,log,*,parent,arm):
    from greedy_decision_bank import greedy_batch
    from explicit_decision_credit import hit
    root=log.parent.parent;state=json.loads((root/'configs'/parent/'run.json').read_bytes())
    assert adapter_hashes(adapter)==state['fit'][arm]['hashes']
    base,tok=load_model();model,_=build_adapter(base,recipe('T35'),adapter);model.eval();assert model.generation_config.repetition_penalty==1.1
    digits=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
    hard=[r for r in rows if template_of(r['expression'])==TEMPLATES[-1]]
    assert len(hard)==234
    seen={};basic={}
    with torch.inference_mode():
        for i in range(0,len(hard),8):
            short=hard[i:i+8]
            for row,g in zip(short,greedy_batch(model,tok,short,messages),strict=True):
                q=row['expression'];prompt=tok.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)
                seen[q]=(prompt,g)
                basic[q]=dict(expression=q,miss=g['prediction']!=int(row['answer']),greedy=g['text'],
                              candidates=stage_candidates(model,prompt,g,tok,digits))
        offered=select(list(basic.values()));active=[];totals=Counter();by={t:Counter() for t in TEMPLATES}
        path=log/'common-rollouts.jsonl'
        with path.open('x') as f:
            for i,row in enumerate(rows):
                q=row['expression'];lab=int(row['answer']);r=basic.get(q,dict(expression=q,miss=False,greedy=None,candidates={}))
                r.update(trials=[],group=None,counts=[]);draws=0
                # Try both written stages if selected for both. Start with the smaller native margin.
                for j,fam in enumerate(sorted(offered.get(q,[]),key=lambda t:(r['candidates'][t][0],t))):
                    prompt,g=seen[q];margin,col,choices=r['candidates'][fam];prefix=g['ids'][:col]
                    finals=greedy_ends(model,tok,prompt,prefix,choices);gg=[int(hit(q,t,lab)) for t in finals]
                    trial=dict(family=fam,greedy=finals,hits=gg);r['trials'].append(trial)
                    if gg[0]==gg[1]:continue
                    ids,texts=ending_draws(model,tok,prompt,prefix,choices,1140001+2*i+j,1.1);draws+=8
                    counts=outcome_counts(q,texts,lab);trial.update(sampled=texts,counts=counts)
                    if (gg[1]-gg[0])*(counts[1]-counts[0])>=2:
                        r.update(family=fam,margin=margin,counts=counts,group=dict(prompt=prompt,prefix=prefix,choices=choices,ids=ids,texts=texts))
                        active.append(r);break
                ok=bool(r['group']);c=dict(groups=1,hard=q in seen,miss=r['miss'],offered=q in offered,draws=draws,
                    changed_groups=ok,repairs=ok and r['miss'],product=ok and r['family']=='product',subtraction=ok and r['family']=='subtraction',
                    high=ok and policy_mass(r['margin'])>=.5,low=ok and policy_mass(r['margin'])<=.2)
                totals.update(c);by[template_of(q)].update(c)
                f.write(json.dumps(r,allow_nan=False)+'\n')
    return dict(passed=passes(active),counts=dict(totals),by_template={t:dict(c) for t,c in by.items()},
                rollout_sha256=sha256(path.read_bytes()).hexdigest())
