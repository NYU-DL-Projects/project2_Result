"""Matched online GRPO on a panel of original training mistakes and six-template anchors."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from missed_equation_grpo import PLAN as SOURCE
from missed_equation_rivals import EquationRival, matched_trainers
from odds_screen import sample_groups
from opening_signal import split_premium
from pooled_schedule import training_batches
from pooled_training import train_scheduled
from pooled_split_credit import pool_trainer, beyond_quartets
from mixed_panel_grpo import run_pair
from reward import parse_answer
from written_digit_forks import fork_positions
from place_value import linked_styles
from group_workflow import drive_results

# These original training questions were identified by T97 before its optimizer ran.
HISTORICAL_RUN = "12-07-07-15_D_grpo-reward-sampling-T97-fromT92-error-exploration"
HISTORICAL_HASH = "ff04ba2f2fd3c953b412b4ef766f5af61e6f5cacef05576b2d14383499ca2fbc"
FOCUS = ('13 * 21 - 74', '30 * 96 - 79', '36 * 53 - 69', '38 * 54 - 32', '42 * 73 - 50', '43 * 73 - 39', '49 * 92 - 88', '58 * 83 - 94', '69 * 99 - 29', '73 * 84 - 67', '87 * 88 - 38', '97 * 99 - 19')

def screen_counts(selected, groups):
    by_question=defaultdict(list)
    for r,g in zip(selected,groups,strict=True):
        if r["expression"]!=g["expression"] or len(g["texts"])!=8:
            raise ValueError("Unexpected frozen sampling panel")
        by_question[r["expression"]].append(g["texts"])
    labels={r["expression"]:int(r["answer"]) for r in selected}
    total=Counter()
    for q,quartets in by_question.items():
        delta, positions=beyond_quartets(q,quartets,labels[q])
        old=[any(fork_positions(q,x,labels[q])[0]) for x in quartets]
        newly_active={i//8 for i,p in enumerate(positions) if p and not old[i//8]}
        material=any(abs(v)*8/len(p)>=1 for v,p in zip(delta,positions,strict=True) if p)
        for ts in quartets:
            for t in ts:
                linked=bool(linked_styles(q,t,exact_place=True,split_factor="second"))
                total.update(draws=1,linked=linked,correct_linked=linked and parse_answer(t)==labels[q])
        total.update(material_questions=material,new_g8=len(newly_active),positive=sum(x>0 for x in delta),
                     negative=sum(x<0 for x in delta),positions=sum(map(len,positions)))
    return dict(total)

def passed(s):
    return (s["material_questions"]>=5 and s["new_g8"]>=10 and s["positive"]>=4
            and s["negative"]>=12 and s["linked"]>=.9*s["draws"] and s["exact_priority_violations"]==0)

def screen(adapter,rows,messages,rewards,log):
    focus=[r for r in rows if r["expression"] in FOCUS]
    if len(focus)!=12 or set(r["expression"] for r in focus)!=set(FOCUS):
        raise ValueError("All twelve previously observed training mistakes must be present")
    selected=focus*4
    path=log/"frozen-screen.jsonl"
    result=sample_groups(adapter,selected,messages,rewards,path,policy_type=EquationRival,batch_seed=9817)
    result.update(screen_counts(selected,[json.loads(s) for s in path.read_bytes().splitlines()]))
    result["passed"]=passed(result)
    return result

def from_history(kit):
    from missed_equation_grpo import hard_panel
    from group_workflow import read_rows
    root=drive_results()
    config=json.loads((root/'configs'/HISTORICAL_RUN/'run.json').read_bytes())
    if config["run_id"]!=HISTORICAL_RUN or config["stage"]!="complete":
        raise ValueError("A finished source run is required")
    raw=(root/'logs'/HISTORICAL_RUN/'frozen-greedy.jsonl').read_bytes()
    if sha256(raw).hexdigest()!=HISTORICAL_HASH:
        raise ValueError("Historical training observations changed")
    original={r['id']:r for r in hard_panel(read_rows(kit/'train.csv'))}
    selected={}
    for l in raw.splitlines():
        record=json.loads(l); r=original[record['id']]; value=parse_answer(record['completion'])
        if value!=record['prediction']:
            raise ValueError("A historical final answer differs from the recorded parser")
        if value!=int(r['answer']):selected[r['expression']]=value
    if set(selected)!=set(FOCUS):
        raise ValueError("Training mistakes do not match the registered twelve expressions")
    return selected

def factories(kit,misses):
    scope=matched_trainers(kit,misses)['rival']
    def factory(audit,*,apply):
        return pool_trainer(scope(audit),audit,apply=apply)
    return {'local':partial(factory,apply=False),'pooled':partial(factory,apply=True)}


PLAN = dict(SOURCE, task="T98", feature="pooled-forks", counts=(21,21,18,18,30,72),
            hard_priority=FOCUS, priority_count=len(FOCUS), panel_seed=9801,
            make_batches=partial(training_batches,focus=FOCUS,seed=9804), scheduled_runner=train_scheduled,
            rewards={"local":split_premium,"pooled":split_premium}, reward_screen=screen,
            protocol=("Continue T92 fork with the fixed corrected Q21 check prompt. In both arms, "
                      "give each of T97's twelve original training misses two updates of 32 fresh draws. "
                      "Give the other 168 expressions eight fresh draws each in mixed-template updates. "
                      "Apply the same equation-specific exploration on the twelve targets in both arms. "
                      "Retain ordinary reward, opening credit, and final-outcome credit within G8. "
                      "Only the treatment also compares four simultaneous G8 sets for the same expression. "
                      "Accept different digits after an identical written result prefix only in full linked "
                      "splits ending in opposite final outcomes, when at least one G8 lacked a local fork "
                      "signal. Center the final-hit indicator across participating draws and assign eight "
                      "units of token weight per draw, divided across its matched positions. No arithmetic "
                      "checks or reference traces. Before fitting, require five training questions with a "
                      "one-unit advantage change, ten newly informative G8 sets, four positively credited "
                      "and twelve negatively credited draws, at least 90% linked traces and zero priority "
                      "violations. Both arms use 66 updates and 2112 draws, followed by unconstrained greedy "
                      "replay. Promote one endpoint only above 292/300 development with all 50 hard chains "
                      "linked and at least 45 correct hard finals. Rank by overall exact, correct linked "
                      "hard finals and then the local arm."))


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    run_pair(kit,trainers_by_arm=factories(kit,from_history(kit)),**PLAN)
