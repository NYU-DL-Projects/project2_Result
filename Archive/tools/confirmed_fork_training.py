"""Clipped GRPO on independently confirmed branches of the frozen policy, with equal signed mass."""
from hashlib import sha256
import json
from time import monotonic

import torch
from transformers import get_linear_schedule_with_warmup, set_seed

from group_model import build_adapter, load_model, save_adapter
from group_recipes import recipe
from mixed_opening import MixedOpening
from shared_digit_rollouts import token_batches
from soft_gate_pilot import adapter_hashes


def full_batches(rows):
    """Three full-batch updates. Ineligible questions have zero loss in both arms."""
    return [[r["expression"] for r in rows] for _ in range(3)]


def train(source, endpoint, rows, log, report, correct_work_reward, *, updates, render_prompt,
          train_seed, max_prompt_length, reward_fn, trainer_wrapper, scheduled_questions):
    set_seed(train_seed)
    arm=log.stem
    if arm not in ("diffuse","focused") or scheduled_questions!=full_batches(rows) or updates!=3:
        raise ValueError("Expected the registered three shared full-batch updates")
    bank=log.parent/"common-rollouts.jsonl"
    groups=list(map(json.loads,bank.read_text().splitlines()))
    if [g["expression"] for g in groups]!=scheduled_questions[0]:
        raise ValueError("Training questions or order changed")
    active=[g for g in groups if any(g["branch_shifts"])]
    if len(active)<6:
        raise ValueError("Insufficient replicated branches")
    base,tok=load_model()
    model,count=build_adapter(base,recipe("T35"),source)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.config.use_cache=False
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.)
    scheduler=get_linear_schedule_with_warmup(optimizer,0,updates)
    policy=MixedOpening(tok,strength=2.5)
    start_time=monotonic()
    with log.open("x") as stream:
        for step in range(1,updates+1):
            optimizer.zero_grad(set_to_none=True)
            for g in active:
                raw=g["branch_shifts"]
                pos=sum(v>0 for v in raw); neg=sum(v<0 for v in raw)
                if not (pos and neg):
                    raise ValueError("A confirmed natural fork needs both sampled digits")
                # The two digit choices receive equal question weight regardless of sample frequency.
                shifts=[v/(8*(pos if v>0 else neg)) for v in raw]
                if abs(sum(shifts))>1e-7:
                    raise ValueError("Signed branch weights do not balance")
                col=len(g["probe"]["prefix"]); clipped=0
                for start,ids,mask,lp in token_batches(model,tok,policy,g):
                    weights=torch.zeros_like(lp)
                    behavior=torch.zeros_like(lp)
                    for j in range(len(ids)):
                        i=start+j
                        behavior[j,mask[j]]=lp.new_tensor(g["behavior_logps"][i])
                        if shifts[i]:
                            if arm=="focused":
                                weights[j,col]=shifts[i]
                            else:
                                weights[j,mask[j]]=shifts[i]/len(g["ids"][i])
                    if not any(shifts[start:start+len(ids)]):
                        continue
                    ratio=torch.exp(torch.where(mask,lp-behavior,0.))
                    cut=ratio.clamp(.8,1.2)
                    clipped+=int(((ratio!=cut)&(weights!=0)).sum().item())
                    objective=torch.minimum(ratio*weights,cut*weights)
                    (-objective.sum()/len(active)).backward()
                stream.write(json.dumps(dict(update=step,expression=g['expression'],shifts=shifts,
                    token_location=col if arm=="focused" else None,clipped=clipped),allow_nan=False)+"\n")
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();scheduler.step();stream.flush()
            report("training",optimizer_step=step,active_questions=len(active),gradient_norm=float(norm))
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-start_time,parameters=count,updates=updates,active_questions=len(active),
                hashes=adapter_hashes(endpoint),rollout_sha256=sha256(bank.read_bytes()).hexdigest())
