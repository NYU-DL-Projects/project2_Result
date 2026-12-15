"""Match equal numbers of updates on paired model proposals, learning one digit or both."""
from hashlib import sha256
from time import monotonic
import json
import torch
from transformers import set_seed,get_linear_schedule_with_warmup
from explicit_decision_credit import finish_advantages
from group_recipes import recipe
from group_model import build_adapter,load_model,save_adapter
from soft_gate_pilot import adapter_hashes

def batches(rows):
    return [[r['expression'] for r in rows] for _ in range(4)]

def transformed(lp,tokens,history):
    past=torch.zeros_like(lp,dtype=torch.bool)
    past.scatter_(1,history,True)
    probs=torch.where(past,torch.where(lp<0,lp*1.1,lp/1.1),lp).log_softmax(-1)
    return probs.gather(1,tokens[:,None])[:,0]

def path_logprobs(model,g):
    base=g['prompt']+g['prefix']
    paths=torch.tensor(g['paths'],device=model.device)
    ctx=torch.tensor([base,base],device=model.device)
    full=torch.cat((ctx,paths[:,:1]),dim=1)
    logits=model(input_ids=full,logits_to_keep=2,use_cache=False).logits.float()
    return torch.stack((transformed(logits[:,0],paths[:,0],ctx),transformed(logits[:,1],paths[:,1],full)),dim=1)

def train(source,endpoint,rows,log,report,correct_work_reward,*,updates,render_prompt,train_seed,
          max_prompt_length,reward_fn,trainer_wrapper,scheduled_questions):
    if updates!=4 or scheduled_questions!=batches(rows) or log.stem not in ('first','window'):raise ValueError('Unexpected schedule or arm')
    set_seed(train_seed);bank=log.parent/'common-rollouts.jsonl'
    groups=[g for g in map(json.loads,bank.read_text().splitlines()) if g['group']]
    gold={r['expression']:int(r['answer']) for r in rows}
    base,tok=load_model();model,count=build_adapter(base,recipe('T35'),source)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.);sched=get_linear_schedule_with_warmup(opt,0,updates)
    with torch.no_grad():
        behavior={r['expression']:path_logprobs(model,r['group']).detach() for r in groups}
    before=monotonic()
    with log.open('x') as f:
        for step in range(1,updates+1):
            opt.zero_grad(set_to_none=True)
            for r in groups:
                q=r['expression'];g=r['group'];adv=finish_advantages(q,g['texts'],gold[q])
                current=path_logprobs(model,g);delta=current-behavior[q]
                scores=delta[:,0] if log.stem=='first' else delta.sum(dim=1)
                ratios=(2*scores.softmax(0)).repeat_interleave(4);a=ratios.new_tensor(adv);cut=ratios.clamp(.8,1.2)
                (-torch.minimum(ratios*a,cut*a).mean()/len(groups)).backward()
                f.write(json.dumps(dict(update=step,expression=q,advantages=adv,ratios=ratios.detach().tolist(),
                    old=behavior[q].tolist(),current=current.detach().tolist(),allocation=log.stem),allow_nan=False)+'\n')
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();sched.step();f.flush()
            report('training',optimizer_step=step,active_questions=len(groups),gradient_norm=float(norm))
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-before,parameters=count,updates=updates,active_questions=len(groups),
                hashes=adapter_hashes(endpoint),rollout_sha256=sha256(bank.read_bytes()).hexdigest())
