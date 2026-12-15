"""Test additional terminal credit on a sampled alternative to an actual greedy training error."""
from collections import Counter
from functools import partial
import gc
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from greedy_rescue import rescue_offsets, rescue_weights
from group_recipes import TEMPLATES, template_of
from later_choice_grpo import PLAN as SOURCE
from linked_outcome import suffix_trainer
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from odds_screen import sample_groups
from opening_signal import split_premium
from place_value import linked_styles
from reward import INVALID, parse_answer
from suffix_sampling import experiment_prompt
from written_digit_forks import fork_positions, position_weights


def hard_panel(rows):
    return [r for r in rows if template_of(r["expression"]) == TEMPLATES[-1]
            and not r["expression"].split()[2].endswith("0")]


def select_draw_panel(rows, predictions):
    misses, anchors = {}, []
    for row, prediction in zip(rows, predictions, strict=True):
        value = parse_answer(prediction["completion"])
        if row["id"] != prediction["id"] or value != prediction["prediction"]:
            raise ValueError("Training predictions and original questions do not match")
        if value == int(row["answer"]):
            anchors.append(row)
        elif value != INVALID:
            misses[row["expression"]] = value
    rng = Random(9602)
    selected = [r for r in rows if r["expression"] in misses]
    selected = rng.sample(selected, min(32, len(selected))) + rng.sample(anchors, min(8,len(anchors)))
    rng.shuffle(selected)
    return misses, selected


def summarize_rescues(selected, groups, misses):
    totals = Counter(dict(comparisons=0, sampled_rescues=0, material_groups=0, anchors=0,
                          anchor_coverage=0, positive_draws=0, negative_draws=0))
    for row, group in zip(selected, groups, strict=True):
        q, gold = row["expression"], int(row["answer"])
        if group["expression"] != q:
            raise ValueError("Unexpected draw order")
        texts = group["texts"]
        linked_hit = any(parse_answer(t)==gold and linked_styles(q,t,exact_place=True,split_factor="second")
                         for t in texts)
        if q not in misses:
            totals.update(anchors=1, anchor_coverage=int(linked_hit))
            continue
        extra = rescue_offsets(q,texts,gold,misses[q])
        base, _, forks = fork_positions(q,texts,gold)
        if any(x*y<=0 for x,y in zip(base,extra,strict=True) if y):
            raise ValueError("A rescue must agree with the ordinary terminal advantage")
        material = any(abs(y)*8/len(pos)>=1 for y,pos in zip(extra,forks,strict=True) if y)
        totals.update(sampled_rescues=int(linked_hit), comparisons=int(any(extra)), material_groups=int(material),
                      positive_draws=sum(x>0 for x in extra), negative_draws=sum(x<0 for x in extra))
    return dict(totals)


def screen_rescues(adapter, rows, messages, rewards, log, *, kit, misses):
    import group_model
    import torch

    hard = hard_panel(rows)
    with TemporaryDirectory() as scratch:
        path = Path(scratch)/"predictions.csv"
        args = SimpleNamespace(kit=kit, adapter=adapter, split="train", prompt="q21-check",
                               output=path, dtype="bf16", max_new_tokens=128)
        group_model.predict(args,rows=hard,render_prompt=experiment_prompt)
        raw = path.with_suffix(".jsonl").read_bytes()
        with (log/"frozen-greedy.jsonl").open("xb") as out:
            out.write(raw)
    gc.collect()
    torch.cuda.empty_cache()
    predictions = [json.loads(line) for line in raw.splitlines()]
    missed, selected = select_draw_panel(hard,predictions)
    misses.update(missed)
    path = log/"frozen-screen.jsonl"
    stats = sample_groups(adapter,selected,messages,rewards,path,policy_type=MixedOpening,batch_seed=9603)
    groups = [json.loads(line) for line in path.read_bytes().splitlines()]
    stats.update(summarize_rescues(selected,groups,misses))
    stats.update(scanned=len(hard), wrong_integer_greedy=len(misses),
                 screened_misses=sum(r["expression"] in misses for r in selected))
    stats["passed"] = (stats["material_groups"]>=4 and stats["sampled_rescues"]>=5
                       and stats["anchor_coverage"]>=7 and stats["exact_priority_violations"]==0)
    return stats


def trainers(kit, misses):
    def factory(audit):
        return suffix_trainer(audit, active=True, kit=kit,
                              credit_positions=partial(rescue_weights,misses=misses,audit=audit),
                              sampling_policy=MixedOpening)
    return {"ordinary":partial(suffix_trainer, active=True,kit=kit,
                               credit_positions=partial(position_weights,concentrate=True),
                               sampling_policy=MixedOpening),
            "rescue":factory}


PLAN = dict(SOURCE, task="T96", feature="greedy-rescues", panel_seed=9601,
            counts=(32,32,16,16,32,128), rewards={"ordinary":split_premium,"rescue":split_premium},
            reward_screen=screen_rescues,
            protocol=(
                "Run the frozen parent greedily on the nonzero-ones multiply–subtract expressions in "
                "the 256-question training panel. Keep its wrong final answers for training bookkeeping. "
                "With the usual four guided and four ordinary opening draws, sample up to 32 of its "
                "wrong answers and eight correctly answered anchors. Count a comparison when a correct "
                "linked completion and a linked completion repeating the parent's wrong final choose "
                "different result digits after an identical written prefix. Both arms retain the "
                "split reward, opening credit and ordinary terminal credit on written digit forks. "
                "The rescue arm adds two times the centered final-hit indicator only on these competing "
                "draws, using the same digit positions and eight units of weight per draw as the ordinary "
                "arm. Require at least four missed training questions with a token advantage change "
                "of at least one, five with a correct linked alternative, seven covered anchors, "
                "and zero priority violations before either arm trains. Use the same 64 G8 updates per "
                "arm. Confirm one endpoint only above 292/300 development, with all 50 multiply–subtract "
                "chains linked and at least 45 correct linked finals. Rank eligible arms by overall "
                "accuracy, correct linked finals, then ordinary. All evaluation uses unconstrained greedy decoding."
            ))


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    misses = {}
    plan = dict(PLAN,reward_screen=partial(screen_rescues,kit=kit,misses=misses))
    run_pair(kit,trainers_by_arm=trainers(kit,misses),**plan)
