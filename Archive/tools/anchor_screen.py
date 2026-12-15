"""Check whether final-outcome feedback differentiates specific branches on fresh training draws."""
from collections import Counter
from hashlib import sha256
import json

from anchor_credit import correct_example, outcome_branches
from group_recipes import TEMPLATES, template_of
from group_workflow import drive_results, read_rows, split_rows
from odds_screen import sample_groups
from reward import parse_answer


class NativeSampling:
    def __init__(self, tokenizer, **kwargs):
        self.audit = {"sampler": "unmodified model distribution"}

    def processor(self, enabled, width, input_ids, scores):
        return scores


def historical_anchors(kit, manifests, expected):
    root = drive_results()
    gold = {r["expression"]:int(r["answer"]) for r in read_rows(kit/"train.csv")}
    excluded = {r["expression"] for split in ("holdout","validation") for r in split_rows(kit,split)}
    selected = set()
    for rel,digest in manifests.items():
        raw = (root/"logs"/rel).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected historical training log")
        for line in raw.splitlines():
            group = json.loads(line)
            q,texts = group["expression"],group["texts"]
            if q in excluded or len(texts) != 8:
                raise ValueError("Expected an original training G8")
            if (template_of(q) != TEMPLATES[-1] and any(correct_example(q,t,gold[q]) for t in texts)
                    and any(parse_answer(t) != gold[q] for t in texts)):
                selected.add(q)
    if selected != set(expected):
        raise ValueError("Historical mixed-question list changed")


def summarize_anchors(rows, records):
    counts = Counter()
    templates = set()
    for row,rec in zip(rows,records,strict=True):
        q = row["expression"]
        if q != rec["expression"]:
            raise ValueError("Training expressions must be scored in registered order")
        ds,ps = outcome_branches(q,rec["texts"],rec["sampled_ids"],int(row["answer"]))
        material = any(abs(d)*8/len(p) >= 1. for d,p in zip(ds,ps,strict=True) if p)
        if material:
            templates.add(template_of(q))
        counts.update(material=material,positive=sum(d>0 for d in ds),negative=sum(d<0 for d in ds),
                      positions=sum(map(len,ps)),questions=1)
    return dict(counts, material_templates=sorted(templates))


def screen(adapter,rows,messages,rewards,log, *, anchors):
    selected = sorted((r for r in rows if r["expression"] in anchors),key=lambda r:r["expression"])
    if len(selected)!=len(anchors) or any(template_of(r["expression"])==TEMPLATES[-1] for r in selected):
        raise ValueError("Screen needs all registered non-hard anchors")
    path = log/"frozen-screen.jsonl"
    out = sample_groups(adapter,selected,messages,rewards,path,policy_type=NativeSampling,
                        batch_seed=9907,store_sampled_tokens=True)
    stats = summarize_anchors(selected,map(json.loads,path.read_bytes().splitlines()))
    out["anchor_screen"] = stats
    out["passed"] = (stats["material"]>=5 and len(stats["material_templates"])>=2 and stats["positive"]>=6
                     and stats["negative"]>=5 and out["exact_priority_violations"]==0)
    return out
