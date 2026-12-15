"""Probe two model-proposed product digits, then generate unrestricted continuations."""
import json
from collections import Counter
from hashlib import sha256

import torch
from transformers import GenerationConfig, set_seed

from adaptive_rollouts import collect
from group_model import build_adapter, load_model, completion_length
from group_recipes import TEMPLATES, template_of, recipe
from mixed_opening import MixedOpening
from product_branch_credit import measure, written_product_tokens
from shared_digit_rollouts import token_batches
from subtraction_forks import subtraction_forks


def choose_site(model,group,digit_ids):
    seq = group["ids"][0]
    sites = written_product_tokens(group["texts"][0], seq, digit_ids)
    if not sites:
        return None
    device = model.device
    prompt = group["prompt"]
    inp = torch.tensor([prompt+seq[:-1]],device=device)
    logits = model(input_ids=inp,use_cache=False,logits_to_keep=len(seq)).logits[0,sites].float()
    probs = logits.softmax(-1)[:,digit_ids]
    values,which = probs.topk(2,dim=-1)
    k = int(values[:,1].argmax())
    if float(values[k,1]) < .001:
        return None
    pos = sites[k]
    return dict(prefix=seq[:pos],choices=[digit_ids[i] for i in which[k].tolist()],
                probabilities=values[k].tolist())


def complete_branches(model,tok,prompt,probe,seed):
    prefix=probe["prefix"]
    entries = [prompt+prefix+[token] for token in probe["choices"] for _ in range(4)]
    seed_length=len(prefix)+1
    budget=128-seed_length
    if budget<1:
        raise ValueError("Product probe consumed the completion budget")
    set_seed(seed)
    ids=torch.tensor(entries,device=model.device)
    ends=model.generation_config.eos_token_id
    config=GenerationConfig(do_sample=True,temperature=1.,top_p=1.,top_k=None,repetition_penalty=1.,
                            max_new_tokens=budget,eos_token_id=ends,pad_token_id=tok.pad_token_id)
    seqs=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=True,
                        generation_config=config)[:,ids.shape[1]:].tolist()
    endset={ends} if isinstance(ends,int) else set(ends)
    full=[entry[len(prompt):]+tail[:completion_length(tail,endset)[0]]
          for entry,tail in zip(entries,seqs,strict=True)]
    texts=tok.batch_decode(full,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return [texts[:4],texts[4:]]


def screen(adapter,rows,messages,rewards,log):
    base,tok=load_model()
    model,_=build_adapter(base,recipe("T35"),adapter)
    model.eval()
    digits=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
    policy=MixedOpening(tok,strength=2.5)
    counts=Counter()
    path=log/"common-rollouts.jsonl"
    with torch.no_grad(), path.open("x") as out:
        for offset in range(0,len(rows),4):
            selected=rows[offset:offset+4]
            groups=collect(model,tok,policy,selected,messages,105031+offset*4)
            for j,(g,row) in enumerate(zip(groups,selected,strict=True)):
                q,label=row["expression"],int(row["answer"])
                delta,_,base_positions,eligible=subtraction_forks(q,g["texts"],label)
                g.update(expression=q,delta=delta,eligible=eligible,control=base_positions,
                         product=base_positions,behavior_logps=[],probe=None)
                if template_of(q) in (TEMPLATES[2],TEMPLATES[4],TEMPLATES[5]):
                    probe=choose_site(model,g,digits)
                    if probe:
                        probe["texts"]=complete_branches(model,tok,g["prompt"],probe,105501+offset+j)
                        g["probe"]=probe
                shifts=measure(g,label)
                g["branch_shifts"]=shifts
                for _,_,mask,logps in token_batches(model,tok,policy,g):
                    g["behavior_logps"].extend(lp[m].tolist() for lp,m in zip(logps,mask))
                counts.update(groups=1,draws=len(g["texts"]),probed=int(bool(g["probe"])),
                              changed_groups=int(any(shifts)),positive=sum(v>0 for v in shifts),
                              negative=sum(v<0 for v in shifts))
                out.write(json.dumps(g,allow_nan=False)+"\n")
            out.flush()
            if offset%20==0: print("Frozen product screen",dict(counts),flush=True)
    return dict(passed=bool(counts["changed_groups"]>=10 and counts["positive"] and counts["negative"]),
                counts=dict(counts),rollout_sha256=sha256(path.read_bytes()).hexdigest())
