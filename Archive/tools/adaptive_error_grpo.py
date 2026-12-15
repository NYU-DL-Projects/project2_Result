"""T103 compares T92's structural reward with a final-distance tie-breaker."""
from functools import partial
import json
from pathlib import Path
from random import Random

from adaptive_rollouts import collect, prepare_group, train_adaptive
from later_choice_grpo import PLAN as SOURCE
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from pooled_split_grpo import FOCUS


def batches(rows):
    rng = Random(10304)
    focus = set(FOCUS)
    rest = [r["expression"] for r in rows if r["expression"] not in focus]
    if len(rest)!=108 or len(rows)!=120 or not focus <= {r["expression"] for r in rows}:
        raise ValueError("The registered panel must contain all twelve prior training mistakes")
    rng.shuffle(rest)
    visits = sorted(focus) * 4
    # Put one historical error in every possible batch, with no duplicate expression within a batch.
    rng.shuffle(visits)
    groups = [[] for _ in range(39)]
    for q in visits:
        available = [g for g in groups if q not in g and len(g)<4]
        rng.choice([g for g in available if len(g)==min(map(len,available))]).append(q)
    for g in groups:
        while len(g)<4:
            g.append(rest.pop())
        rng.shuffle(g)
    if rest:
        raise ValueError("Unused training questions")
    return groups


def screen(adapter, rows, messages, rewards, log):
    import torch
    from group_model import load_model
    from peft import PeftModel
    base,tok = load_model()
    model = PeftModel.from_pretrained(base,str(adapter),is_trainable=False).eval()
    model.requires_grad_(False)
    policy = MixedOpening(tok,strength=2.5,temperature=8.)
    focus = [r for r in rows if r["expression"] in FOCUS]
    counts=dict(questions=0,retries=0,rescues=0,all_wrong=0,distance_contrasts=0)
    with (log/"frozen-screen.jsonl").open("x") as out:
        for i in range(0,len(focus),4):
            selected=focus[i:i+4]
            for g,r in zip(collect(model,tok,policy,selected,messages,103050+i),selected,strict=True):
                record,*_=prepare_group(g,r,False)
                counts["questions"]+=1
                counts["retries"]+=record["draws"]==16
                counts["rescues"]+=record["draws"]==16 and record["exact"]>0
                counts["all_wrong"]+=not record["exact"]
                counts["distance_contrasts"]+=any(record["distance_offsets"])
                out.write(json.dumps(record)+"\n")
    return dict(passed=True,**counts)


PLAN = dict(SOURCE, task="T103", feature="adaptive-error", counts=(12,12,12,12,12,60),
            hard_priority=FOCUS,priority_count=12,panel_seed=10301,train_seed=10303,
            rewards={"ordinary":split_premium,"capped":split_premium},reward_screen=screen,
            audited_trainer=None,make_batches=batches,scheduled_runner=train_adaptive,
            train_guidance="T92 mixed opening, temperature 1.0, G8 with a single conditional G8 retry",
            protocol=("Start both arms from T92 fork step 30. Use the same 120 eligible training expressions "
                      "and 39 updates on four questions each. Revisit the twelve previously identified "
                      "training mistakes four times each. Maintain sampling temperature 1 and T92's opening "
                      "policy. Draw eight more only on a question whose first eight all miss, including "
                      "non-target anchors. Pool its eight or sixteen draws before computing T92 advantages "
                      "and digit-fork credit. Equalize per-question loss weight. In the capped arm only, "
                      "when all sixteen miss, give linked multiply–subtract traces extra advantage equal to "
                      "one quarter of their within-linked centered negative final error capped at 100, divided "
                      "by 100. Invalid and unlinked draws get zero extra credit. Use only supplied final labels. "
                      "Record frozen reward contrasts, retry frequency, rescues and actual training exposure. "
                      "Compare both arms on the same 300 greedy holdout questions and 50 multiply–subtract "
                      "questions. Promote above 292 overall with all 50 linked and at least 44 correct linked, "
                      "breaking ties by overall, correct linked count, then ordinary."))

if __name__=="__main__":
    import sys
    run_pair(Path(sys.argv[1]),**PLAN)
