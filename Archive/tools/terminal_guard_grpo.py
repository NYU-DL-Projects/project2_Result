"""Protect single-operation stopping while retaining the learned multiplication split."""
from functools import partial
from pathlib import Path
import json

from anchor_credit import anchor_trainer
from greedy_tail_credit import tail_weights
from greedy_tail_grpo import frozen_hits
from group_workflow import drive_results
from linked_outcome import suffix_trainer
from mixed_opening import MixedOpening
from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from place_credit_grpo import PLAN as REFERENCE
from soft_gate_pilot import adapter_hashes
from stop_probe import screen
from terminal_action import trainer_actions

DRIFT_RUN="12-07-08-55_D_grpo-reward-sampling-T101-fromT92-decimal-places"
DRIFT_HASH="74d15ee620a2b0f4099f274af5756b2ec3693a7574a1217c56c7b8283597b13e"


def drift_adapter():
    root=drive_results()
    state=json.loads((root/"configs"/DRIFT_RUN/"run.json").read_bytes())
    adapter=root/"checkpoints"/DRIFT_RUN/"all"/"step-0030"
    hashes=adapter_hashes(adapter)
    if (state["stage"]!="complete" or state["parent"]!=REFERENCE["parent"] or
        state["source_hashes"]["adapter_model.safetensors"]!=REFERENCE["weight"] or
        hashes!=state["fit"]["all"]["hashes"] or hashes["adapter_model.safetensors"]!=DRIFT_HASH):
        raise ValueError("The terminal-drift reference must be the recorded T101 all-digit endpoint")
    return adapter


def factories(kit,hits):
    def factory(audit,*,apply):
        rule=partial(tail_weights,greedy_hits=hits,audit=audit,apply=True)
        inherited=suffix_trainer(audit,active=True,kit=kit,sampling_policy=MixedOpening,credit_positions=rule)
        return anchor_trainer(inherited,audit,apply=apply,actions=trainer_actions)
    return {"ordinary":partial(factory,apply=False),"stop":partial(factory,apply=True)}


PLAN=dict(REFERENCE,task="T102",feature="terminal-action",rewards={"ordinary":split_premium,"stop":split_premium},
          reward_screen=screen,
          protocol=("Reproduce T101 all-digit GRPO from T92 fork with identical prompts, 120 original training questions, "
                    "30 G8 updates, optimizer, seed and split-specific training credit. On one-operation training questions "
                    "only, identify the first standalone FINAL line whose integer equals the supplied final label. Add "
                    "+0.25 advantage at the sampled end token if it stops cleanly, or -0.75 at the first nonblank "
                    "token that spoils this final if it continues. Each selected action gets eight units of token weight. "
                    "This binary terminal reward uses a fixed 0.75 baseline so eight correct stopping actions can still "
                    "receive credit. Other question types receive the original GRPO update. Before fitting, collect native "
                    "G8 on the 36 one-operation training questions under both T92 and the recorded T101 all-digit checkpoint. "
                    "Require at least 150 clean source stops, at least eight observed harmful continuations in the drifted "
                    "checkpoint and five at-risk training expressions across two templates. An expression qualifies if it "
                    "shows a harmful continuation or its first sampled clean stop assigns at least 5% native probability "
                    "to nonblank tokens and less than 95% to EOS. Both screens require zero final-priority violations. "
                    "Evaluate both arms with unrestricted greedy decoding. Promote only above 292/300 development with all "
                    "50 multiply–subtract chains and at least 45 correct linked finals. Break ties by overall accuracy, "
                    "correct linked finals and the ordinary control."))

if __name__=="__main__":
    import sys
    kit=Path(sys.argv[1]);hits=frozen_hits(kit)
    run_pair(kit,trainers_by_arm=factories(kit,hits),**dict(PLAN,reward_screen=partial(screen,drift=drift_adapter())))
