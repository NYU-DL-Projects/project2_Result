"""Confirm that sampling alternatives still help terminal outcomes under the deployed repetition setting."""
from collections import Counter
from hashlib import sha256
import json
import torch
from transformers import GenerationConfig,set_seed

from decoder_digit_credit import gate,processed_pair,suppression
from explicit_decision_credit import outcome_counts,qualifies
from group_model import build_adapter,completion_length,load_model
from group_recipes import recipe,template_of,TEMPLATES

REFERENCE='12-07-13-42_D_grpo-reward-sampling-T108-fromT106-challenger-digits'


def measure(model,prompt,prefix,choices):
    """Request raw and processed scores for exactly one free greedy token on its original prefix."""
    ids=torch.tensor([prompt+prefix],device=model.device)
    eos=model.generation_config.eos_token_id
    out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,num_beams=1,
                       max_new_tokens=1,return_dict_in_generate=True,output_logits=True,output_scores=True,
                       use_cache=True,pad_token_id=eos if isinstance(eos,int) else eos[0])
    raw=out.logits[0][0,choices].float().tolist()
    post=out.scores[0][0,choices].float().tolist()
    penalty=model.generation_config.repetition_penalty
    expected=processed_pair(raw,choices,prompt+prefix,penalty)
    if max(abs(a-b) for a,b in zip(post,expected))>.025:
        raise ValueError('The observed generation processor differs from the registered repetition transformation')
    return dict(raw=raw,processed=post,suppression=suppression(raw,post),
                picked=int(out.sequences[0,-1]),raw_argmax=int(out.logits[0][0].argmax()))


def ending_draws(model,tok,prompt,prefix,choices,seed,penalty):
    set_seed(seed);starts=[prompt+prefix+[c] for c in choices for _ in range(4)]
    seq=torch.tensor(starts,device=model.device);eos=model.generation_config.eos_token_id
    cfg=GenerationConfig(do_sample=True,temperature=1.,top_p=1.,top_k=None,repetition_penalty=penalty,
                         max_new_tokens=127-len(prefix),pad_token_id=tok.pad_token_id,eos_token_id=eos)
    tails=model.generate(input_ids=seq,attention_mask=torch.ones_like(seq),generation_config=cfg,use_cache=True)[:,seq.shape[1]:].tolist()
    ends={eos} if isinstance(eos,int) else set(eos)
    ids=[a[len(prompt):]+b[:completion_length(b,ends)[0]] for a,b in zip(starts,tails,strict=True)]
    flat=tok.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return ids,[flat[:4],flat[4:]]


def screen(adapter,rows,messages,rewards,log):
    root=log.parent.parent;state=json.loads((root/'configs'/REFERENCE/'run.json').read_bytes())
    ref=root/'logs'/REFERENCE/'common-rollouts.jsonl';prior_hash=sha256(ref.read_bytes()).hexdigest()
    if (state['stage']!='complete' or state['parent']!=adapter.parent.parent.name
            or state['source']!='/'.join(adapter.parts[-2:]) or state['reward_screen']['rollout_sha256']!=prior_hash):
        raise ValueError('T108 measurement and exact frozen source are required')
    base,tok=load_model();model,_=build_adapter(base,recipe('T35'),adapter);model.eval()
    penalty=model.generation_config.repetition_penalty
    if abs(penalty-1.1)>1e-7:raise ValueError('The active greedy generation configuration changed')
    totals=Counter();by={t:Counter() for t in TEMPLATES};active=[]
    target=log/'common-rollouts.jsonl'
    with torch.no_grad(),ref.open() as past,target.open('x') as file:
        for i,(line,row) in enumerate(zip(past,rows,strict=True)):
            q=row['expression'];p=json.loads(line);assert q==p['expression']
            old=p['confirmed'];g=dict(expression=q,measurement=None,counts=[],group=None)
            passed=False
            if old:
                prompt=tok.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)
                assert prompt==old['prompt']
                choices=old['choices'];prefix=old['prefix']
                g['measurement']=measure(model,prompt,prefix,choices)
                ids,texts=ending_draws(model,tok,prompt,prefix,choices,110001+i,penalty)
                g['counts']=outcome_counts(q,texts,int(row['answer']))
                g['group']=dict(prompt=prompt,prefix=prefix,choices=choices,ids=ids,texts=texts)
                passed=qualifies(g['counts'])
                if passed:active.append(g)
            pos=sum(g['counts']) if passed else 0
            c=dict(groups=1,probed=bool(old),draws=8 if old else 0,changed_groups=passed,
                   suppressed=passed and g['measurement']['suppression']>=1,
                   changed_ranking=bool(old) and (g['measurement']['raw_argmax']!=g['measurement']['picked']),
                   positive=pos,negative=8-pos if passed else 0)
            totals.update(c);by[template_of(q)].update(c)
            file.write(json.dumps(g,allow_nan=False)+'\n')
    return dict(passed=gate(active),counts=dict(totals),by_template={t:dict(cs) for t,cs in by.items()},
                repetition_penalty=penalty,source_rollout_sha256=prior_hash,rollout_sha256=sha256(target.read_bytes()).hexdigest())
