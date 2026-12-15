"""On identical terminal-proven repair groups, test a KL guard for fragile correct decisions."""
from hashlib import sha256
from time import monotonic
import json
import torch
from transformers import get_linear_schedule_with_warmup,set_seed
from decoder_digit_training import pair_logits
from explicit_decision_credit import finish_advantages
from group_model import build_adapter,load_model,save_adapter
from group_recipes import recipe
from soft_gate_pilot import adapter_hashes
from sibling_credit import forward_kl

def batches(rows):
    return [[r['expression'] for r in rows] for _ in range(4)]

def full_next(model,g):
    ctx=torch.tensor([g['prompt']+g['prefix']],device=model.device)
    logits=model(input_ids=ctx,logits_to_keep=1,use_cache=False).logits[0,-1].float()
    return logits.log_softmax(0)

def train(source,endpoint,rows,log,report,correct_work_reward,*,updates,render_prompt,train_seed,
          max_prompt_length,reward_fn,trainer_wrapper,scheduled_questions):
    if updates!=4 or scheduled_questions!=batches(rows):raise ValueError('Expected four matched updates')
    set_seed(train_seed);bank=log.parent/'common-rollouts.jsonl'
    records=[r for r in map(json.loads,bank.read_text().splitlines()) if r['group']]
    repair=[r for r in records if r['miss']];guards=[r for r in records if not r['miss']]
    gold={r['expression']:int(r['answer']) for r in rows}
    base,tok=load_model();model,count=build_adapter(base,recipe('T35'),source)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.);sched=get_linear_schedule_with_warmup(opt,0,updates)
    with torch.no_grad():
        behavior={r['expression']:pair_logits(model,r['group']).detach() for r in repair}
        teacher={r['expression']:full_next(model,r['group']).detach() for r in guards}
    start=monotonic()
    with log.open('x') as f:
        for step in range(1,updates+1):
            opt.zero_grad(set_to_none=True)
            for r in repair:
                q=r['expression'];g=r['group'];adv=finish_advantages(q,g['texts'],gold[q])
                pair=pair_logits(model,g);ratio=(2*(pair-behavior[q]).softmax(0)).repeat_interleave(4)
                a=ratio.new_tensor(adv);loss=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()/len(repair);loss.backward()
                f.write(json.dumps(dict(update=step,expression=q,role='repair',advantages=adv,ratios=ratio.detach().tolist(),
                                        old=behavior[q].tolist(),current=pair.detach().tolist()),allow_nan=False)+'\n')
            for r in guards:
                q=r['expression']
                with torch.set_grad_enabled(log.stem=='guard-kl'):
                    dist=full_next(model,r['group']);kl=forward_kl(teacher[q],dist)
                    if log.stem=='guard-kl':(0.25*kl/len(guards)).backward()
                f.write(json.dumps(dict(update=step,expression=q,role='guard',kl=float(kl.detach()),
                                       coefficient=0.25 if log.stem=='guard-kl' else 0.),allow_nan=False)+'\n')
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();sched.step();f.flush()
            report('training',optimizer_step=step,repairs=len(repair),guards=len(guards),gradient_norm=float(norm))
    with torch.no_grad():
        end_kl={r['expression']:float(forward_kl(teacher[r['expression']],full_next(model,r['group']))) for r in guards}
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-start,parameters=count,updates=updates,repairs=len(repair),guards=len(guards),
                final_kl=end_kl,hashes=adapter_hashes(endpoint),rollout_sha256=sha256(bank.read_bytes()).hexdigest())
