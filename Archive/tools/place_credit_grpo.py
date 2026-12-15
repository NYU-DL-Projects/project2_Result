"""Compare two allocations of the same signed final-outcome advantage."""
from collections import Counter
from functools import partial
import json
from pathlib import Path

from decimal_columns import middle_places
from greedy_tail_credit import late_choices,tail_weights
from greedy_tail_grpo import PLAN as BASE,FOCUS_PANEL,frozen_hits
from group_workflow import drive_results
from held_training_odds import measure
from linked_outcome import suffix_trainer
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from odds_screen import sample_groups
from opening_signal import split_premium
from place_value import linked_styles

HISTORY="12-07-07-15_D_grpo-reward-sampling-T97-fromT92-error-exploration/rival.jsonl"
HISTORY_HASH="c70845f876e736f15024a7750f6f6c07f329a88dc9fe0494042a2c82e5b61307"


def compare(rows,groups,hits):
    c=Counter()
    changed={True:set(),False:set()}
    for row,group in zip(rows,groups,strict=True):
        q=row["expression"];ts=group["texts"]
        if group["expression"]!=q:
            raise ValueError("Unexpected training draw order")
        ds,slots=late_choices(q,ts,int(row["answer"]),hits[q])
        for t,d,wide in zip(ts,ds,slots,strict=True):
            c.update(draws=1,linked=bool(linked_styles(q,t,exact_place=True,split_factor="second")))
            if not wide:
                continue
            narrow=middle_places(t,wide) or wide
            c.update(positive=d>0,negative=d<0,wide_positions=len(wide),narrow_positions=len(narrow))
            if abs(d)*(8/len(narrow)-8/len(wide))>=1:
                changed[d>0].add(q)
    return dict(c,rescued=len(changed[True]),regressed=len(changed[False]))


def eligible(c):
    return (c["rescued"]>=4 and c["regressed"]>=4 and c["positive"]>=8 and c["negative"]>=8
            and c["narrow_positions"]<=.65*c["wide_positions"] and c["linked"]>=.9*c["draws"])


def screen(adapter,rows,messages,rewards,log,*,hits):
    selected=sorted((r for r in rows if r["expression"] in FOCUS_PANEL),key=lambda r:r["expression"])
    if len(selected)!=36:
        raise ValueError("Expected the same 36 training expressions")
    path=log/"frozen-screen.jsonl"
    result=sample_groups(adapter,selected,messages,rewards,path,policy_type=MixedOpening,batch_seed=10119)
    c=compare(selected,map(json.loads,path.read_bytes().splitlines()),hits)
    result.update(place_contrast=c,passed=eligible(c) and result["exact_priority_violations"]==0)
    return result


def factories(kit,hits):
    def factory(audit,*,selection):
        weights=partial(tail_weights,greedy_hits=hits,audit=audit,apply=True,select_positions=selection)
        return suffix_trainer(audit,active=True,kit=kit,sampling_policy=MixedOpening,credit_positions=weights)
    return {"all":partial(factory,selection=None),"middle":partial(factory,selection=middle_places)}


PLAN=dict(BASE,task="T101",feature="decimal-places",train_seed=10123,rewards={"all":split_premium,"middle":split_premium},
          reward_screen=screen,
          protocol=("Repeat T100's matched 120-question training panel from T92 fork using a new shared seed. "
                    "Preserve the linked split and the signed credit for a final answer that reverses the "
                    "frozen greedy outcome. The control spreads eight units over all written addition and "
                    "subtraction result digits. Concentrate the same eight units on the tens and hundreds "
                    "positions in the treatment. Select positions by counting characters from the right, "
                    "independently of the emitted number or any gold digit. Fall back to the full digit span "
                    "if neither place exists. On an independent seed, require a one-unit increase on four "
                    "rescued and four regressed training expressions, eight positive and eight negative "
                    "draws, at most 65% of the original digit positions, at least 90% full links and zero "
                    "priority violations. Only then run 30 matched G8 updates per arm. Measure native log odds "
                    "for eleven fixed pairs of competing digits on eleven original training expressions "
                    "excluded from these updates. The two alternatives came from T97 draws with different "
                    "terminal outcomes. Report these odds descriptively. Select by 300-question development "
                    "accuracy above 292, with all 50 hard splits and at least 45 correct hard finals. "
                    "Break ties by overall accuracy, correct linked finals and then the all-digit control."))

if __name__=="__main__":
    import sys
    kit=Path(sys.argv[1]);hits=frozen_hits(kit)
    probe=partial(measure,kit=kit,history=drive_results()/"logs"/HISTORY,manifest=HISTORY_HASH)
    run_pair(kit,trainers_by_arm=factories(kit,hits),endpoint_probe=probe,
             **dict(PLAN,reward_screen=partial(screen,hits=hits)))
