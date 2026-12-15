"""Measure how securely a frozen adapter ends its own correct single-operation answers."""
from collections import Counter
from functools import partial
import json

from group_recipes import TEMPLATES,template_of
from odds_screen import sample_groups
from anchor_screen import NativeSampling
from terminal_action import group_actions


def material(rows,groups,probes):
    stats=Counter()
    strong=set(); categories=set()
    for r,g in zip(rows,groups,strict=True):
        q=r["expression"];stats["draws"]+=8
        if g["expression"]!=q:raise ValueError("Wrong original expression")
        row=probes[q];positive=row["clean_stops"];negative=row["harmful_continuations"]
        stats.update(clean=positive,harmful=negative,questions=1)
        # Non-whitespace mass or an observed harmful continuation is material.
        if negative or (row.get("nonblank_probability",0)>=.05 and row.get("eos_probability",1)<.95):
            strong.add(q);categories.add(template_of(q))
    return dict(stats,material_questions=len(strong),material_templates=sorted(categories))


def signals(adapter,rows,messages,groups):
    import torch
    from peft import PeftModel
    from group_model import load_model
    base,tok=load_model("bf16")
    model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False).eval()
    ends=model.generation_config.eos_token_id
    end_ids={ends} if isinstance(ends,int) else set(ends)
    decode=partial(tok.decode,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    # Decode each vocabulary entry once. Count ordinary, nonblank continuations only.
    # Reserved IDs not represented by the tokenizer are excluded.
    vocabsize=model.get_output_embeddings().weight.shape[0]
    symbols=set(tok.all_special_ids)
    active=[i for i in sorted(set(tok.get_vocab().values())) if i<vocabsize and i not in symbols]
    mask=torch.zeros(vocabsize,dtype=torch.bool,device=model.device)
    for offset in range(0,len(active),4096):
        part=active[offset:offset+4096]
        decoded=tok.batch_decode([[i] for i in part],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        mask[[i for i,x in zip(part,decoded,strict=True) if x.strip()]]=True
    result={}
    with torch.inference_mode():
        for r,g in zip(rows,groups,strict=True):
            q=r["expression"];seq=g["sampled_ids"]
            d,positions=group_actions(q,g["texts"],seq,int(r["answer"]),end_ids,decode)
            result[q]=item=dict(clean_stops=sum(x>0 for x in d),harmful_continuations=sum(x<0 for x in d),
                                positions=positions,shifts=d)
            idx=next((i for i,x in enumerate(d) if x>0),None)
            if idx is None:continue
            prompt=tok.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)
            stop=positions[idx][0]
            ids=torch.tensor([prompt+seq[idx][:stop]],device=model.device)
            logits=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            prob=logits.softmax(0)
            item.update(draw=idx,eos_probability=float(prob[list(end_ids)].sum()),
                        nonblank_probability=float(prob[mask].sum()))
    return result


def eligible(source,drift):
    return (source["clean"]>=150 and drift["material_questions"]>=5 and drift["harmful"]>=8
            and len(drift["material_templates"])>=2)


def screen(adapter,rows,messages,rewards,log,*,drift):
    import gc
    import torch
    selected=sorted((r for r in rows if template_of(r["expression"]) in TEMPLATES[:3]),
                    key=lambda r:r["expression"])
    if len(selected)!=36:raise ValueError("Expected 12 each of the three single-operation templates")
    checks={}
    for key,ckpt,file in (("source",adapter,"frozen-screen"),("drift",drift,"drift-screen")):
        path=log/(file+".jsonl")
        raw=sample_groups(ckpt,selected,messages,rewards,path,policy_type=NativeSampling,
                          batch_seed=10219,store_sampled_tokens=True)
        gc.collect();torch.cuda.empty_cache()
        groups=list(map(json.loads,path.read_bytes().splitlines()))
        probes=signals(ckpt,selected,messages,groups)
        stats=material(selected,groups,probes)
        checks[key]=dict(raw,terminal_actions=probes,stop_signal=stats)
        gc.collect();torch.cuda.empty_cache()
    return dict(checks["source"],reference_screen=checks["drift"],
                passed=eligible(checks["source"]["stop_signal"],checks["drift"]["stop_signal"])
                         and all(v["exact_priority_violations"]==0 for v in checks.values()))
