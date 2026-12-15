"""Matched GRPO with final-outcome feedback restricted to emitted addition and subtraction digits."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from group_workflow import drive_results,read_rows,split_rows
from greedy_tail_credit import late_choices,tail_weights
from history_forks_grpo import PLAN as ANCESTOR
from linked_outcome import suffix_trainer
from missed_equation_grpo import PLAN as SOURCE
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from odds_screen import sample_groups
from opening_signal import split_premium
from place_value import linked_styles
from pooled_split_grpo import HISTORICAL_RUN,HISTORICAL_HASH,FOCUS
from reward import parse_answer
from training_history_panel import MIXED_EXPRESSIONS
from written_digit_forks import fork_positions

ANCHORS = tuple(sorted(Random(10003).sample(sorted(MIXED_EXPRESSIONS),24)))
FOCUS_PANEL = tuple(sorted((*FOCUS,*ANCHORS)))


def frozen_hits(kit):
    root = drive_results()
    cfg = json.loads((root/"configs"/HISTORICAL_RUN/"run.json").read_bytes())
    if (cfg["stage"]!="complete" or cfg["parent"]!=SOURCE["parent"] or
        cfg["source_hashes"]["adapter_model.safetensors"]!=SOURCE["weight"]):
        raise ValueError("Training reference must be the same frozen T92 endpoint")
    by_id = {r["id"]:r for r in read_rows(kit/"train.csv")}
    excluded = {r["expression"] for split in ("holdout","validation") for r in split_rows(kit,split)}
    raw = (root/"logs"/HISTORICAL_RUN/"frozen-greedy.jsonl").read_bytes()
    if sha256(raw).hexdigest()!=HISTORICAL_HASH:
        raise ValueError("Greedy training observations changed")
    hits = {}
    for g in map(json.loads,raw.splitlines()):
        row = by_id[g["id"]]
        q = row["expression"]
        value = parse_answer(g["completion"])
        if value!=g["prediction"] or q in excluded or q in hits:
            raise ValueError("Invalid training baseline")
        hits[q] = value==int(row["answer"])
    if (len(hits)!=211 or {q for q,h in hits.items() if not h}!=set(FOCUS) or
        not all(hits[q] for q in ANCHORS) or len(set(FOCUS_PANEL))!=36):
        raise ValueError("Wrong frozen training panel")
    return hits


def screen_stats(selected,groups,hits):
    counts=Counter()
    active=defaultdict(set)
    for row,g in zip(selected,groups,strict=True):
        q=row["expression"];gold=int(row["answer"]);ts=g["texts"]
        if g["expression"]!=q:
            raise ValueError("Frozen question order differs")
        ds,ps=late_choices(q,ts,gold,hits[q])
        _,_,ordinary=fork_positions(q,ts,gold)
        counts.update(positive=sum(a>0 for a in ds),negative=sum(a<0 for a in ds),
                      positions=sum(map(len,ps)),draws=len(ts),
                      new_positions=sum(len(set(p)-set(b)) for p,b in zip(ps,ordinary,strict=True)),
                      linked=sum(bool(linked_styles(q,t,exact_place=True,split_factor="second")) for t in ts))
        for d,p in zip(ds,ps,strict=True):
            if p and abs(d)*8/len(p)>=1:
                active["regressed" if hits[q] else "rescued"].add(q)
    return dict(counts,regressed=len(active["regressed"]),rescued=len(active["rescued"]))


def qualifies(s):
    return (s["rescued"]>=4 and s["regressed"]>=4 and s["positive"]>=8 and s["negative"]>=8
            and s["new_positions"]>=32 and s["linked"]>=.9*s["draws"])


def screen(adapter,rows,messages,rewards,log,*,hits):
    selected=sorted((r for r in rows if r["expression"] in FOCUS_PANEL),key=lambda r:r["expression"])
    if len(selected)!=36:
        raise ValueError("Expected 12 previous greedy errors and 24 correct anchors")
    path=log/"frozen-screen.jsonl"
    result=sample_groups(adapter,selected,messages,rewards,path,policy_type=MixedOpening,batch_seed=10019)
    result["terminal_flips"]=screen_stats(selected,map(json.loads,path.read_bytes().splitlines()),hits)
    result["passed"]=qualifies(result["terminal_flips"]) and result["exact_priority_violations"]==0
    return result


def factories(kit,hits):
    def factory(audit,*,apply):
        return suffix_trainer(audit,active=True,kit=kit,sampling_policy=MixedOpening,
                              credit_positions=partial(tail_weights,greedy_hits=hits,audit=audit,apply=apply))
    return {"ordinary":partial(factory,apply=False),"late":partial(factory,apply=True)}


PLAN=dict(ANCESTOR,task="T100",parent_task="T92",parent=SOURCE["parent"],arm=SOURCE["arm"],weight=SOURCE["weight"],
          feature="terminal-flips",counts=(12,12,12,12,12,60),panel_seed=10001,train_seed=233,
          hard_priority=FOCUS_PANEL,priority_count=len(FOCUS_PANEL),
          rewards={"ordinary":split_premium,"late":split_premium},reward_screen=screen,
          protocol=("Use T92 fork and its recorded greedy final-answer outcome on 211 original training "
                    "expressions. Both arms retain its split reward, literal links, mixed opening sampler and "
                    "credit at competing written digits. The treatment reinforces complete split draws that "
                    "rescue a greedy miss and downweights complete draws that miss a previously correct answer. "
                    "Assign eight units of signed weight per such draw across the digits it wrote on the right "
                    "of its addition and subtraction equations. Only the prior final hit or miss is consulted. "
                    "The model receives the original prompt. Screen one fresh G8 on each of twelve prior errors "
                    "and 24 previously correct hard training questions. Require a token-advantage change of at "
                    "least one on four rescued and four regressed expressions, eight positive and eight negative "
                    "draws, 32 previously uncredited digit positions, at least 90% linked draws and zero final "
                    "priority violations. If eligible, run 30 matched updates on 120 questions. Official replay "
                    "requires development above 292/300, 50 complete hard splits and at least 45 correct hard "
                    "finals. Break ties by overall accuracy, hard correct and then ordinary."))

if __name__=="__main__":
    import sys
    kit=Path(sys.argv[1]);hits=frozen_hits(kit)
    run_pair(kit,trainers_by_arm=factories(kit,hits),**dict(PLAN,reward_screen=partial(screen,hits=hits)))
