"""Independently replicate final-answer differences between naturally observed digit choices."""
from collections import Counter
from hashlib import sha256
import json
import torch

from group_model import build_adapter, load_model
from group_recipes import recipe
from group_workflow import drive_results
from observed_result_branches import choose_observed, observed_shifts
from product_branch_sampling import complete_branches
from soft_gate_pilot import adapter_hashes

REFERENCE = "12-07-12-50_D_grpo-reward-sampling-T105-fromT104-product-probe"


def screen(adapter, rows, messages, rewards, log):
    root=drive_results()
    prior=json.loads((root/"configs"/REFERENCE/"run.json").read_bytes())
    prior_path=root/"logs"/REFERENCE/"common-rollouts.jsonl"
    content=prior_path.read_bytes()
    checksum=sha256(content).hexdigest()
    if (prior["stage"]!="complete" or prior["source_hashes"]!=adapter_hashes(adapter)
            or prior["reward_screen"]["rollout_sha256"]!=checksum):
        raise ValueError("Frozen reference checkpoint or shared samples changed")
    groups=list(map(json.loads,content.splitlines()))
    if [g["expression"] for g in groups]!=[r["expression"] for r in rows]:
        raise ValueError("Expected the same questions and order as T105")
    base,tok=load_model()
    model,_=build_adapter(base,recipe("T35"),adapter)
    model.eval()
    digits=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
    path=log/"common-rollouts.jsonl"
    counts=Counter()
    with torch.no_grad(), path.open("x") as out:
        for i,(g,row) in enumerate(zip(groups,rows,strict=True)):
            label=int(row["answer"])
            probe=choose_observed(g,label,digits)
            g["probe"]=probe
            if probe:
                probe["texts"]=complete_branches(model,tok,g["prompt"],probe,106501+i)
            shifts=observed_shifts(g,label)
            g["branch_shifts"]=shifts
            g["focused"]=g.pop("product")
            g["diffuse"]=g.pop("control")
            if g["diffuse"]!=g["focused"]:
                raise ValueError("Pre-existing subtraction allocation differs")
            nonmajority=False
            if any(shifts):
                better=0 if probe["natural_rates"][0]>probe["natural_rates"][1] else 1
                n=probe["natural_counts"]
                nonmajority=n[better]<=n[1-better]
            counts.update(groups=1,draws=len(g["texts"]),probed=bool(probe),changed_groups=any(shifts),
                          positive=sum(v>0 for v in shifts),negative=sum(v<0 for v in shifts),
                          confirmed_nonmajority=nonmajority)
            out.write(json.dumps(g,allow_nan=False)+"\n")
    passed=counts["changed_groups"]>=6 and counts["confirmed_nonmajority"]>=2 and counts["positive"] and counts["negative"]
    return dict(passed=bool(passed),counts=dict(counts),source_rollout_sha256=checksum,
                rollout_sha256=sha256(path.read_bytes()).hexdigest())
