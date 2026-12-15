"""Matched branch-only and branch-plus-suffix GRPO for balanced, model-proposed digit alternatives."""
from hashlib import sha256
import json
from time import monotonic
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import get_linear_schedule_with_warmup,set_seed

from explicit_decision_credit import finish_advantages
from group_model import build_adapter,load_model,save_adapter
from group_recipes import recipe
from soft_gate_pilot import adapter_hashes


def replay(model,tok,g):
    from trl.trainer.utils import selective_log_softmax
    device=model.device;prefix=g['prompt'];col=len(g['prefix'])
    for start in (0,4):
        rows=[torch.tensor(ids,device=device) for ids in g['ids'][start:start+4]]
        ids=pad_sequence(rows,batch_first=True,padding_value=tok.pad_token_id)
        mask=torch.arange(ids.shape[1],device=device)[None,:]<torch.tensor([len(r) for r in rows],device=device)[:,None]
        prompts=torch.tensor(prefix,device=device).expand(len(rows),-1)
        sequence=torch.cat((prompts,ids),dim=1)
        attention=torch.cat((torch.ones_like(prompts),mask.long()),dim=1)
        logits=model(input_ids=sequence,attention_mask=attention,logits_to_keep=ids.shape[1]+1,use_cache=False).logits[:,:-1,:]
        chosen=selective_log_softmax(logits,ids).float()
        pair=logits[:,col,g['choices']].float()
        yield start,mask,chosen,pair


def behavior(model,tok,g):
    g['old_logps']=[];g['old_pair_logits']=[]
    for _,mask,lp,pair in replay(model,tok,g):
        g['old_logps'].extend(x[m].tolist() for x,m in zip(lp,mask))
        g['old_pair_logits'].extend(pair.tolist())


def full_batches(rows):
    return [[r['expression'] for r in rows] for _ in range(3)]


def train(source,endpoint,rows,log,report,correct_work_reward,*,updates,render_prompt,train_seed,
          max_prompt_length,reward_fn,trainer_wrapper,scheduled_questions):
    if log.stem not in ('suffix','decision') or updates!=3 or scheduled_questions!=full_batches(rows):
        raise ValueError("Expected the registered paired training protocol")
    set_seed(train_seed)
    bank=log.parent/'common-rollouts.jsonl'
    rows_by_q={r['expression']:r for r in rows}
    groups=[g for g in map(json.loads,bank.read_text().splitlines()) if g.get('confirmed')]
    model,tok=load_model()
    model,count=build_adapter(model,recipe('T35'),source)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;model.train()
    params=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.)
    scheduler=get_linear_schedule_with_warmup(optimizer,0,updates);clock=monotonic()
    with log.open('x') as stream:
        for step in range(1,updates+1):
            optimizer.zero_grad(set_to_none=True)
            for record in groups:
                q=record['expression'];g=record['confirmed'];col=len(g['prefix'])
                adv=finish_advantages(q,g['texts'],int(rows_by_q[q]['answer']))
                clipped=0
                for start,mask,lp,pair in replay(model,tok,g):
                    old=torch.zeros_like(lp)
                    weights=torch.zeros_like(lp)
                    for j in range(len(lp)):
                        i=start+j;old[j,mask[j]]=lp.new_tensor(g['old_logps'][i])
                        n=len(g['ids'][i])-col
                        if log.stem=='decision':weights[j,col]=adv[i]
                        else:weights[j,col:col+n]=adv[i]/n
                    # The exploration proposal puts mass 1/2 on each offered digit;
                    # relative logits parameterize a tilt around that balanced proposal.
                    old_pair=pair.new_tensor(g['old_pair_logits'][start:start+4])
                    correction=2*(pair-old_pair).softmax(-1)[:,start//4]
                    native=torch.exp(torch.where(mask,lp-old,0.))
                    ratio=torch.cat((native[:,:col],correction[:,None],native[:,col+1:]),dim=1)
                    cut=ratio.clamp(.8,1.2)
                    clipped+=int(((ratio!=cut)&(weights!=0)).sum().item())
                    (-torch.minimum(ratio*weights,cut*weights).sum()/(8*len(groups))).backward()
                stream.write(json.dumps(dict(update=step,expression=q,advantages=adv,position=col,
                    allocation=log.stem,clipped=clipped),allow_nan=False)+'\n')
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();scheduler.step();stream.flush()
            report("training",optimizer_step=step,active_questions=len(groups),gradient_norm=float(norm))
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-clock,parameters=count,updates=updates,active_questions=len(groups),
                hashes=adapter_hashes(endpoint),rollout_sha256=sha256(bank.read_bytes()).hexdigest())
