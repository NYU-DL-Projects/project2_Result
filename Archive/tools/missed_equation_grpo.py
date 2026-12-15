"""T97 matches 32 ordinary and 32 equation-specific draws on actual training errors."""
from collections import Counter
from functools import partial
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from greedy_rescue_grpo import PLAN as PARENT_PLAN, hard_panel
from greedy_rescue import rescue_offsets
from missed_equation_rivals import EquationRival, matched_trainers
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from odds_screen import sample_groups
from opening_signal import split_premium
from place_value import linked_styles
from reward import INVALID, parse_answer
from suffix_sampling import experiment_prompt
from written_digit_forks import fork_positions


def error_rows(rows, predictions):
    selected, misses = [], {}
    for row, record in zip(rows,predictions,strict=True):
        value = parse_answer(record["completion"])
        if row["id"] != record["id"] or value != record["prediction"]:
            raise ValueError("Unexpected greedy prediction or row order")
        if value not in (INVALID,int(row["answer"])):
            selected.append(row)
            misses[row["expression"]] = value
    return selected, misses


def tally(rows, groups, misses):
    totals = Counter()
    per_question = {}
    for row, group in zip(rows,groups,strict=True):
        q, gold = row["expression"], int(row["answer"])
        if q != group["expression"] or q not in misses or len(group["texts"]) != 8:
            raise ValueError("Missing matched training-error group")
        texts = group["texts"]
        counts = per_question.setdefault(q,Counter())
        counts["groups"] += 1
        for text in texts:
            linked = bool(linked_styles(q,text,exact_place=True,split_factor="second"))
            value = parse_answer(text)
            counts.update(draws=1, linked=linked, correct_linked=linked and value==gold,
                          exact=value==gold, repeated_greedy=value==misses[q])
        _, _, forks = fork_positions(q,texts,gold)
        offsets = rescue_offsets(q,texts,gold,misses[q])
        counts["material_groups"] += any(abs(x)*8/len(f)>=1 for x,f in zip(offsets,forks,strict=True) if x)
    for counts in per_question.values():
        if counts["groups"] != 4:
            raise ValueError("Each training error must receive four independent G8 draws")
        totals.update(counts)
    return per_question, totals


def compare(rows, groups, trials, misses):
    reference, a = tally(rows,groups,misses)
    rival, b = tally(rows,trials,misses)
    wins = {q for q in reference if reference[q]["correct_linked"]}
    chosen = {q for q in rival if rival[q]["correct_linked"]}
    informative = sum(c["material_groups"]>0 for c in rival.values())
    return dict(ordinary_totals=dict(a), rival_totals=dict(b), ordinary_covered=len(wins),
                rival_covered=len(chosen), gained=len(chosen-wins), lost=len(wins-chosen),
                informative_questions=informative, by_question={q:{"ordinary":dict(reference[q]),"rival":dict(rival[q])} for q in reference})


def passes(result):
    a,b = result["ordinary_totals"],result["rival_totals"]
    return (result["gained"]>=2 and result["gained"]-result["lost"]>=1
            and b.get("correct_linked",0)>=a.get("correct_linked",0)+2
            and result["informative_questions"]>=4
            and b.get("linked",0)>=.9*a.get("linked",0) and result["exact_priority_violations"]==0)


def screen(adapter, rows, messages, rewards, log, *, kit, misses):
    import group_model
    import torch

    hard=hard_panel(rows)
    with TemporaryDirectory() as scratch:
        p=Path(scratch)/"predictions.csv"
        args=SimpleNamespace(kit=kit,adapter=adapter,split="train",prompt="q21-check",output=p,
                             dtype="bf16",max_new_tokens=128)
        group_model.predict(args,rows=hard,render_prompt=experiment_prompt)
        raw=p.with_suffix(".jsonl").read_bytes()
        with (log/"frozen-greedy.jsonl").open("xb") as out:
            out.write(raw)
    gc.collect()
    torch.cuda.empty_cache()
    errors, observed = error_rows(hard,[json.loads(line) for line in raw.splitlines()])
    misses.update(observed)
    sample = errors*4
    arms = {}
    draws = {}
    for name, policy in (("frozen-reference",MixedOpening),("frozen-screen",EquationRival)):
        path=log/(name+".jsonl")
        arms[name]=sample_groups(adapter,sample,messages,rewards,path,policy_type=policy,batch_seed=9703)
        draws[name]=[json.loads(line) for line in path.read_bytes().splitlines()]
        gc.collect()
        torch.cuda.empty_cache()
    out=dict(arms["frozen-screen"])
    out.update(compare(sample,draws["frozen-reference"],draws["frozen-screen"],misses))
    out.update(scanned=len(hard),wrong_integer_greedy=len(errors),ordinary_screen=arms["frozen-reference"])
    out["passed"]=passes(out) and out["ordinary_screen"]["exact_priority_violations"]==0
    return out


PLAN=dict(PARENT_PLAN,task="T97",feature="error-exploration",panel_seed=9701,
          counts=(42,42,36,42,72,234),priority_count=0,hard_priority=(),
          rewards={"ordinary":split_premium,"rival":split_premium},reward_screen=screen,
          protocol=("Scan the nonzero-ones multiply–subtract training pool greedily, excluding all "
          "development, official and retention questions. On each wrong integer, collect four fresh "
          "G8 groups per sampler with matched seeds. The candidate lets two plausible digits compete "
          "when emitting a result in one assigned equation per exploratory draw. Allocate one draw "
          "to each of the four written equations, leaving four ordinary draws. Retain the total digit "
          "probability mass, the guided/native opening mix and the original prompt. Require at least "
          "two newly rescued expressions, net gain of at least one, two more correct linked draws, "
          "four training errors with a material correct-versus-greedy contrast, at least 90% of the "
          "ordinary linked count and zero priority violations. Only then run 117 updates per arm on "
          "the same 468 training expressions, using T96's final-outcome rescue credit in both arms "
          "and rival exploration only on frozen greedy errors in the treatment. Use ordinary "
          "unconstrained greedy evaluation. Promote one endpoint above 292/300 on development with "
          "50/50 full split chains and at least 45 correct linked finals. Break ties by correct "
          "linked finals and then the ordinary arm."))


if __name__ == "__main__":
    import sys
    kit=Path(sys.argv[1])
    misses={}
    run_pair(kit,trainers_by_arm=matched_trainers(kit,misses),
             **dict(PLAN,reward_screen=partial(screen,kit=kit,misses=misses)))
