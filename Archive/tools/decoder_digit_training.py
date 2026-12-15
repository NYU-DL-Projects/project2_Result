"""Matched policy-gradient updates on final-outcome-supported choices, using the deployed logit processor."""
from hashlib import sha256
import json
from time import monotonic
import torch
from transformers import get_linear_schedule_with_warmup,set_seed
from decoder_digit_bank import measure
from decoder_digit_credit import mass_by_question
from explicit_decision_credit import finish_advantages,qualifies
from group_model import build_adapter,load_model,save_adapter
from group_recipes import recipe
from soft_gate_pilot import adapter_hashes


def batches(rows):
    return [[r['expression'] for r in rows] for _ in range(6)]


def pair_logits(model,group):
    context=group['prompt']+group['prefix'];choices=group['choices']
    ids=torch.tensor([context],device=model.device)
    pair=model(input_ids=ids,logits_to_keep=1,use_cache=False).logits[0,-1,choices].float()
    seen=torch.tensor([c in context for c in choices],device=model.device)
    return torch.where(seen,torch.where(pair<0,pair*1.1,pair/1.1),pair)


def train(source,endpoint,rows,log,report,correct_work_reward,*,updates,render_prompt,train_seed,
          max_prompt_length,reward_fn,trainer_wrapper,scheduled_questions):
    if updates!=6 or scheduled_questions!=batches(rows):raise ValueError('Expected six matched updates')
    set_seed(train_seed)
    bank=log.parent/'common-rollouts.jsonl'
    groups=[g for g in map(json.loads,bank.read_text().splitlines()) if g['counts'] and qualifies(g['counts'])]
    labels={r['expression']:int(r['answer']) for r in rows}
    weights=mass_by_question(groups,log.stem)
    base,tok=load_model();model,count=build_adapter(base,recipe('T35'),source)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.)
    schedule=get_linear_schedule_with_warmup(optimizer,0,updates)
    with torch.no_grad():
        behavior={r['expression']:pair_logits(model,r['group']).detach() for r in groups}
    start=monotonic()
    with log.open('x') as stream:
        for step in range(1,updates+1):
            optimizer.zero_grad(set_to_none=True)
            for record in groups:
                q=record['expression'];g=record['group']
                adv=finish_advantages(q,g['texts'],labels[q])
                pair=pair_logits(model,g)
                ratio=(2*(pair-behavior[q]).softmax(0)).repeat_interleave(4)
                centered=ratio.new_tensor(adv)
                cut=ratio.clamp(.8,1.2)
                loss=-weights[q]*torch.minimum(ratio*centered,cut*centered).mean()
                loss.backward()
                stream.write(json.dumps(dict(update=step,expression=q,question_weight=weights[q],advantages=adv,
                    old=behavior[q].tolist(),current=pair.detach().tolist(),ratios=ratio.detach().tolist(),
                    clipped=int(((ratio!=cut)&(centered!=0)).sum())),allow_nan=False)+'\n')
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();schedule.step();stream.flush()
            report('training',optimizer_step=step,active_questions=len(groups),gradient_norm=float(norm))
    model.eval()
    with torch.no_grad():
        after={r['expression']:measure(model,r['group']['prompt'],r['group']['prefix'],r['group']['choices']) for r in groups}
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-start,parameters=count,updates=updates,active_questions=len(groups),
                after=after,hashes=adapter_hashes(endpoint),rollout_sha256=sha256(bank.read_bytes()).hexdigest())
