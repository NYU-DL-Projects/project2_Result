"""Stratified branch sampling for original training mistakes that ordinary draws failed to resolve."""
from collections import Counter
from hashlib import sha256
import json
import torch
from transformers import GenerationConfig,set_seed

from explicit_decision_credit import outcome_counts, qualifies, sites_from_logits
from group_model import completion_length
from observed_result_branches import OPERATION
from written_digit_forks import result_digits


def eligible_positions(greedy_ids,text,digits):
    decimal={k:str(i) for i,k in enumerate(digits)}
    token_positions=[i for i,k in enumerate(greedy_ids) if k in decimal]
    characters=[i for i,c in enumerate(text) if c in "0123456789"]
    if [decimal[greedy_ids[i]] for i in token_positions]!=[text[i] for i in characters]:
        raise ValueError("Generated digit positions do not match decoded text")
    positions=dict(zip(characters,token_positions,strict=True))
    found=[]
    for prefix,_ in result_digits(text).values():
        match=OPERATION.search(prefix)
        if match:
            # Last equality uniquely identifies this written RHS even on a chained line.
            pos=positions[len(prefix)]
            if pos<127: found.append((pos,prefix.rfind("=")))
    return found


def choose_sites(model,ids,prompt,text,digits):
    sites=eligible_positions(ids,text,digits)
    if not sites:return []
    inp=torch.tensor([prompt+ids[:-1]],device=model.device)
    logits=model(input_ids=inp,use_cache=False,logits_to_keep=len(ids)).logits[0,[i for i,_ in sites]].float()
    odds=logits.softmax(-1)[:,digits].tolist()
    return sites_from_logits(ids,sites,odds,digits)


def sample_pair(model,tok,prompt,prefix,choices,seed):
    set_seed(seed)
    starts=[prompt+prefix+[c] for c in choices for _ in range(4)]
    ids=torch.tensor(starts,device=model.device)
    ends=model.generation_config.eos_token_id
    cfg=GenerationConfig(do_sample=True,temperature=1.,top_p=1.,top_k=None,repetition_penalty=1.,
                         max_new_tokens=127-len(prefix),eos_token_id=ends,pad_token_id=tok.pad_token_id)
    out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=True,generation_config=cfg)
    endset={ends} if isinstance(ends,int) else set(ends)
    raw=[initial[len(prompt):]+tail[:completion_length(tail,endset)[0]] for initial,tail in
         zip(starts,out[:,ids.shape[1]:].tolist(),strict=True)]
    texts=tok.batch_decode(raw,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return raw,[texts[:4],texts[4:]]


def find_alternative(model,tok,prompt,greedy,question,label,index):
    digits=[tok.encode(str(k),add_special_tokens=False)[0] for k in range(10)]
    main=greedy["ids"]
    sites=choose_sites(model,main,prompt,greedy["text"],digits)
    tested=[];selected=None
    for i,site in enumerate(sites):
        col=site["position"];prefix=main[:col]
        for j,alt in enumerate(site["alternatives"]):
            choices=[main[col],alt]
            seed=108001+100*index+10*i+2*j
            _,texts=sample_pair(model,tok,prompt,prefix,choices,seed)
            counts=outcome_counts(question,texts,label)
            trial=dict(position=col,choices=choices,texts=texts,counts=counts,seed=seed)
            tested.append(trial)
            if not qualifies(counts):continue
            ids,confirmed=sample_pair(model,tok,prompt,prefix,choices,seed+1)
            counts=outcome_counts(question,confirmed,label)
            trial.update(confirmation=confirmed,confirmation_counts=counts)
            if qualifies(counts):
                selected=dict(prompt=prompt,prefix=prefix,choices=choices,ids=ids,texts=confirmed)
                return sites,tested,selected
    return sites,tested,selected
