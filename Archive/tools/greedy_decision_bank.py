"""Collect training-only alternatives to actual unconstrained greedy mistakes on the frozen L4 policy."""
from collections import Counter
from hashlib import sha256
import json
import torch

from adaptive_rollouts import draw
from group_model import build_adapter, completion_length, load_model
from group_recipes import TEMPLATES, recipe, template_of
from mixed_opening import MixedOpening
from observed_result_branches import choose_observed, observed_shifts
from product_branch_sampling import complete_branches
from reward import parse_answer
from shared_digit_rollouts import token_batches


def greedy_batch(model,tok,rows,messages):
    prompts=[tok.apply_chat_template(messages(r["expression"]),tokenize=False,add_generation_prompt=True) for r in rows]
    batch=tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
    result=model.generate(**batch,max_new_tokens=128,do_sample=False,num_beams=1,num_return_sequences=1,
                          pad_token_id=tok.pad_token_id,use_cache=True)
    eos=model.generation_config.eos_token_id
    ends={eos} if isinstance(eos,int) else set(eos)
    for ids in result[:,batch.input_ids.shape[1]:].tolist():
        length,finished=completion_length(ids,ends);ids=ids[:length]
        text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        yield dict(ids=ids,text=text,finished=finished,prediction=parse_answer(text))


def screen(adapter,rows,messages,rewards,log):
    base,tok=load_model()
    model,_=build_adapter(base,recipe("T35"),adapter)
    model.eval()
    digits=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
    policy=MixedOpening(tok,strength=2.5)
    totals=Counter();field_counts={t:Counter() for t in TEMPLATES}
    path=log/"common-rollouts.jsonl"
    with torch.no_grad(),path.open("x") as out:
        for start in range(0,len(rows),8):
            selected=rows[start:start+8]
            greedy=list(greedy_batch(model,tok,selected,messages))
            for j,(row,best) in enumerate(zip(selected,greedy,strict=True)):
                i=start+j;q=row["expression"];lab=int(row["answer"])
                g=dict(expression=q,greedy=best,ids=[],texts=[],probe=None,branch_shifts=[],behavior_logps=[])
                err=best["prediction"]!=lab
                if err:
                    for block in range(3):
                        other=draw(model,tok,policy,[row],messages,107001+4*i+block)[0]
                        g["prompt"]=other["prompt"]
                        g["ids"].extend(other["ids"]);g["texts"].extend(other["texts"])
                        g["probe"]=choose_observed(g,lab,digits,greedy_ids=best["ids"])
                        if g["probe"]:break
                    if g["probe"]:
                        g["probe"]["texts"]=complete_branches(model,tok,g["prompt"],g["probe"],117101+i)
                    g["branch_shifts"]=observed_shifts(g,lab)
                    if any(g["branch_shifts"]):
                        for _,_,mask,logps in token_batches(model,tok,policy,g):
                            g["behavior_logps"].extend(lp[m].tolist() for lp,m in zip(logps,mask))
                rescued=any(parse_answer(t)==lab for t in g["texts"])
                changes=g["branch_shifts"]
                c=dict(groups=1,greedy_misses=err,draws=len(g["texts"]),rescued=rescued,probed=bool(g["probe"]),
                       changed_groups=any(changes),positive=sum(v>0 for v in changes),negative=sum(v<0 for v in changes))
                totals.update(c);field_counts[template_of(q)].update(c)
                out.write(json.dumps(g,allow_nan=False)+"\n")
            out.flush()
            if (start//8)%12==0:print('Greedy training screen',dict(totals),flush=True)
    # Six genuine greedy mistakes supply at least one question per full-batch criterion;
    # require evidence on both the hard template and another two-operation template.
    hard=field_counts[TEMPLATES[-1]]["changed_groups"]
    medium=sum(field_counts[t]["changed_groups"] for t in TEMPLATES[3:5])
    passed=totals["changed_groups"]>=6 and hard>=3 and medium>=1
    return dict(passed=bool(passed),counts=dict(totals),by_template={t:dict(c) for t,c in field_counts.items()},
                rollout_sha256=sha256(path.read_bytes()).hexdigest())
