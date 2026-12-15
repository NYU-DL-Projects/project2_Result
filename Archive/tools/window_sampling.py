"""Propose digit pairs from the frozen model, then check fresh completed final answers."""
from collections import Counter
from hashlib import sha256
import json
import torch
from transformers import GenerationConfig,set_seed
from group_model import build_adapter,completion_length,load_model
from group_recipes import TEMPLATES,recipe,template_of
from explicit_decision_credit import outcome_counts,qualifies
from reward import parse_answer
from window_credit import sites,passed

REFERENCE='12-07-13-56_D_grpo-reward-sampling-T109-fromT107-protect-decisions'

def next_logits(model,context):
    ids=torch.tensor([context],device=model.device)
    logits=model(input_ids=ids,logits_to_keep=1,use_cache=False).logits[0,-1].float()
    past=torch.tensor(sorted(set(context)),device=model.device)
    values=logits[past]
    return logits.scatter(0,past,torch.where(values<0,values*1.1,values/1.1)).log_softmax(0)

def candidates(model,prompt,greedy,digits):
    ids=greedy['ids'];options=[]
    for col in sites(greedy['text'],ids,digits):
        ctx=prompt+ids[:col];first=next_logits(model,ctx)
        external=sorted((k for k in digits if k!=ids[col]),key=lambda k:float(first[k]),reverse=True)[:2]
        rivals=[]
        for a in external:
            second=next_logits(model,ctx+[a])
            for b in sorted(digits,key=lambda k:float(second[k]),reverse=True)[:2]:
                rivals.append((float(first[a]+second[b]),[a,b]))
        rivals.sort(key=lambda v:-v[0])
        # Give each written decimal position its own model-proposed alternate paths.
        options.extend((score,col,other) for score,other in rivals[:3])
    return sorted(options,key=lambda t:(-t[0],t[1],t[2]))[:8]

def endings(model,tok,prompt,prefix,paths,seed):
    set_seed(seed);start=[prompt+prefix+p for p in paths for _ in range(4)]
    ids=torch.tensor(start,device=model.device);eos=model.generation_config.eos_token_id
    cfg=GenerationConfig(do_sample=True,temperature=1.,top_p=1.,top_k=None,repetition_penalty=1.1,
                         max_new_tokens=126-len(prefix),pad_token_id=tok.pad_token_id,eos_token_id=eos)
    more=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=cfg,use_cache=True)[:,ids.shape[1]:].tolist()
    ends={eos} if isinstance(eos,int) else set(eos)
    full=[initial[len(prompt):]+tail[:completion_length(tail,ends)[0]] for initial,tail in zip(start,more,strict=True)]
    text=tok.batch_decode(full,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return full,[text[:4],text[4:]]

def screen(adapter,rows,messages,rewards,log):
    root=log.parent.parent
    old_path=root/'logs'/REFERENCE/'common-rollouts.jsonl';raw=old_path.read_bytes()
    prior={r['expression']:r for r in map(json.loads,raw.splitlines())}
    old_state=json.loads((root/'configs'/REFERENCE/'run.json').read_bytes())
    assert sha256(raw).hexdigest()==old_state['reward_screen']['rollout_sha256']
    from soft_gate_pilot import adapter_hashes
    assert adapter_hashes(adapter)==old_state['source_hashes']
    base,tok=load_model();model,_=build_adapter(base,recipe('T35'),adapter);model.eval()
    digits=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
    assert len(set(digits))==10 and model.generation_config.repetition_penalty==1.1
    path=log/'common-rollouts.jsonl';totals=Counter();by={t:Counter() for t in TEMPLATES};active=[]
    with torch.inference_mode(),path.open('x') as f:
        for idx,row in enumerate(rows):
            q=row['expression'];label=int(row['answer']);prev=prior[q];best=prev['greedy']
            miss=best['prediction']!=label;never=miss and all(parse_answer(t)!=label for t in prev['texts'])
            record=dict(expression=q,miss=miss,no_previous_hit=never,proposals=[],trials=[],group=None,counts=[])
            if miss:
                prompt=tok.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)
                if prev.get('prompt') is not None:assert prompt==prev['prompt']
                ranked=candidates(model,prompt,best,digits); record['proposals']=ranked
                for j,(logp,col,pair) in enumerate(ranked):
                    prefix=best['ids'][:col];paths=[best['ids'][col:col+2],pair];seed=1110001+30*idx+2*j
                    _,txt=endings(model,tok,prompt,prefix,paths,seed)
                    c=outcome_counts(q,txt,label);trial=dict(index=j,counts=c,texts=txt);record['trials'].append(trial)
                    if not qualifies(c):continue
                    ids,txt=endings(model,tok,prompt,prefix,paths,seed+1);c=outcome_counts(q,txt,label)
                    trial.update(confirmed_counts=c,confirmed_texts=txt)
                    if qualifies(c):
                        record.update(group=dict(prompt=prompt,prefix=prefix,paths=paths,ids=ids,texts=txt),counts=c)
                        active.append(record);break
            accepted=bool(record['group']);trials=record['trials'];draws=8*sum(1+('confirmed_counts' in t) for t in trials)
            two=accepted and record['group']['paths'][0][1]!=record['group']['paths'][1][1]
            c=dict(groups=1,greedy_misses=miss,draws=draws,changed_groups=accepted,novel=accepted and never,both_changed=two)
            totals.update(c);by[template_of(q)].update(c)
            f.write(json.dumps(record,allow_nan=False)+'\n')
            if miss:f.flush();print(q,'alternatives',len(trials),'confirmed',accepted,flush=True)
    return dict(passed=passed(active),counts=dict(totals),by_template={s:dict(v) for s,v in by.items()},
                rollout_sha256=sha256(path.read_bytes()).hexdigest(),source_rollout_sha256=sha256(raw).hexdigest())
