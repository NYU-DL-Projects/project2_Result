"""Train matched diffuse GRPO updates, optionally protecting confirmed fragile greedy successes."""
from hashlib import sha256
import json
from time import monotonic
import torch
from transformers import get_linear_schedule_with_warmup,set_seed

from confirmed_fork_training import full_batches
from group_model import build_adapter,load_model,save_adapter
from group_recipes import recipe
from mixed_opening import MixedOpening
from shared_digit_rollouts import token_batches
from soft_gate_pilot import adapter_hashes


def weights_for_question(shifts, is_repair, arm, nrepairs, nguards):
    if arm not in ('repair','protected') or not (nrepairs and nguards):
        raise ValueError('Expected two positive training strata')
    pos=sum(x>0 for x in shifts);neg=sum(x<0 for x in shifts)
    if not pos or not neg:raise ValueError('Expected competing terminal outcomes')
    mass=1/nrepairs if is_repair else (0.25/nguards if arm=='protected' else 0.)
    return [v*mass/(8*(pos if v>0 else neg)) for v in shifts]


@torch.no_grad()
def branch_margins(model,groups,labels):
    """Measure how far each terminal-outcome-supported digit is from the competing choice."""
    model.eval()
    measured={}
    for g in groups:
        q=g['expression'];probe=g['probe'];choices=probe['choices']
        # choose_observed and the independent confirmation agree on the winning side.
        winner=int(probe['natural_rates'][1]>probe['natural_rates'][0])
        native=model(input_ids=torch.tensor([g['prompt']+probe['prefix']],device=model.device),
                     logits_to_keep=1,use_cache=False).logits[0,-1].float()
        pair=native[choices].tolist()
        measured[q]=dict(choices=choices,winner=winner,logits=pair,
                         winner_margin=pair[winner]-pair[1-winner],greedy_token=int(native.argmax()))
    return measured


def train(source,endpoint,rows,log,report,correct_work_reward,*,updates,render_prompt,train_seed,
          max_prompt_length,reward_fn,trainer_wrapper,scheduled_questions):
    arm=log.stem
    if scheduled_questions!=full_batches(rows) or updates!=3:
        raise ValueError('Registered three full-batch updates expected')
    set_seed(train_seed)
    bank=log.parent/'common-rollouts.jsonl'
    groups=[g for g in map(json.loads,bank.read_text().splitlines()) if any(g['branch_shifts'])]
    labels={r['expression']:int(r['answer']) for r in rows}
    nrepairs=sum(g['greedy']['prediction']!=labels[g['expression']] for g in groups)
    nguards=len(groups)-nrepairs
    base,tok=load_model();model,count=build_adapter(base,recipe('T35'),source)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.)
    scheduler=get_linear_schedule_with_warmup(opt,0,updates)
    policy=MixedOpening(tok,strength=2.5);started=monotonic()
    initial=branch_margins(model,groups,labels);model.train()
    with log.open('x') as stream:
        for step in range(1,updates+1):
            opt.zero_grad(set_to_none=True)
            for g in groups:
                q=g['expression'];repair=g['greedy']['prediction']!=labels[q]
                shifts=weights_for_question(g['branch_shifts'],repair,arm,nrepairs,nguards)
                clipped=0
                if any(shifts):
                    for start,ids,mask,lp in token_batches(model,tok,policy,g):
                        old=torch.zeros_like(lp);weight=torch.zeros_like(lp)
                        for j in range(len(ids)):
                            i=start+j;old[j,mask[j]]=lp.new_tensor(g['behavior_logps'][i])
                            weight[j,mask[j]]=shifts[i]/len(g['ids'][i])
                        if not any(shifts[start:start+len(ids)]):continue
                        ratio=torch.exp(torch.where(mask,lp-old,0.))
                        cut=ratio.clamp(.8,1.2)
                        clipped+=int(((ratio!=cut)&(weight!=0)).sum().item())
                        (-torch.minimum(ratio*weight,cut*weight).sum()).backward()
                stream.write(json.dumps(dict(update=step,expression=q,role='repair' if repair else 'guard',
                                            shifts=shifts,clipped=clipped),allow_nan=False)+'\n')
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step();scheduler.step();stream.flush()
            report('training',optimizer_step=step,repairs=nrepairs,guards=nguards,gradient_norm=float(norm))
    final=branch_margins(model,groups,labels)
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-started,parameters=count,updates=updates,repairs=nrepairs,guards=nguards,
                margins_before=initial,margins_after=final,hashes=adapter_hashes(endpoint),rollout_sha256=sha256(bank.read_bytes()).hexdigest())
