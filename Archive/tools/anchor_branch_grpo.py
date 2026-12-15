"""Preserve short arithmetic answers while retaining the learned linked hard-split objective."""
from functools import partial
from pathlib import Path

from anchor_credit import anchor_trainer
from anchor_screen import historical_anchors, screen
from history_forks_grpo import PLAN as BASE
from linked_outcome import suffix_trainer
from mixed_panel_grpo import run_pair
from opening_signal import split_premium
from written_digit_forks import position_weights

HISTORY = {
    "12-07-03-35_D_grpo-reward-sampling-T90-fromT89-linked-outcomes/control.jsonl": "3dc15bfcb5660f4340891c1af1e3bd9ca38a9a1a3c3bc65b06b13851a9951510",
    "12-07-04-04_D_grpo-reward-sampling-T92-fromT90-history-forks/fork.jsonl": "9aa21993fdf45897f5b7597105bcdbfaa1ce462a444ab7cf5f7501f9cd13dd88",
    "12-07-04-44_D_grpo-reward-sampling-T95-fromT92-unanimous-opening/ordinary.jsonl": "b3460423bdf30616a26435234fec5770cbce841d256406dede21fe3eeb11508a",
    "12-07-04-44_D_grpo-reward-sampling-T95-fromT92-unanimous-opening/conditional.jsonl": "fe23210de17dd4bc47bfe43be5097b5ceb4065c83d1913f47bed27a12f5cd86a",
    "12-07-07-15_D_grpo-reward-sampling-T97-fromT92-error-exploration/ordinary.jsonl": "4affae28fb4cf449e0d72e5899286a92d00b2cd1afaaa9d1992f96b901d66662",
    "12-07-07-15_D_grpo-reward-sampling-T97-fromT92-error-exploration/rival.jsonl": "c70845f876e736f15024a7750f6f6c07f329a88dc9fe0494042a2c82e5b61307"
}

ANCHORS = (
    '(23 - 21) * 6',
    '(33 - 25) * 4',
    '(59 - 30) * 7',
    '(80 - 62) * 6',
    '10 + 5 * 6',
    '12 + 19',
    '12 + 62',
    '17 + 85',
    '18 * 4',
    '21 + 3 * 8',
    '27 * 2',
    '27 * 5',
    '33 * 3',
    '37 * 9',
    '38 - 14',
    '43 + 2 * 5',
    '45 * 6',
    '48 * 7',
    '54 + 55',
    '57 * 8',
    '57 + 3 * 6',
    '60 * 2',
    '66 + 4 * 9',
    '66 - 51',
    '74 + 7 * 8',
    '76 * 9',
    '82 * 2',
    '84 + 4 * 5',
    '90 - 29',
    '94 + 7 * 9',
    '97 + 5 * 6',
    '98 * 7',
)

def factories(kit):
    def factory(audit, *, apply):
        previous = suffix_trainer(audit, active=True, kit=kit,
                                  credit_positions=partial(position_weights, concentrate=True))
        return anchor_trainer(previous,audit,apply=apply)
    return {"ordinary":partial(factory,apply=False), "anchor":partial(factory,apply=True)}


PLAN = dict(BASE, task="T99", parent_task="T95", parent="12-07-04-44_D_grpo-reward-sampling-T95-fromT92-unanimous-opening",
            arm="ordinary", weight="1faec67d19cc39d44b50d5583e43c71d575f8c305e30a6ce605649678486f607",
            retention_run="12-07-02-26_D_grpo-reward-sampling-T85-fromT84-branch-odds",
            feature="anchor-branches", counts=(20,16,24,20,24,56), panel_seed=9901,
            priority_count=28, anchor_priority=ANCHORS,
            rewards={"ordinary":split_premium,"anchor":split_premium},
            reward_screen=partial(screen,anchors=ANCHORS),
            protocol=("Start each arm from T95 ordinary, which linked all 50 multiply–subtract development "
                      "traces and answered 45 correctly. Keep the corrected Q21 check prompt, original hard "
                      "opening sampler, scalar reward and eight-unit split digit credit. Use 160 training "
                      "expressions, including 32 non-hard expressions where historical G8 draws had a correct "
                      "worked answer and a wrong final. Sample all non-hard answers from the native distribution. "
                      "For each eligible pair of fresh draws, identify their first different sampled token after "
                      "the same prefix. Credit the branch that ended with a correct worked answer, and downweight "
                      "the one ending wrong. Center across participating draws and divide eight units of token "
                      "weight over each draw's marked positions. A simple correct answer must end directly after "
                      "the original operation and its FINAL line; a medium answer can use one to four equations. "
                      "The controls log the same branches with no extra credit. Neither arm verifies intermediate "
                      "values. Before fitting, require five of 32 original training expressions with a change of "
                      "at least one advantage unit, spanning at least two templates, six positives, five negatives "
                      "and zero correctness-priority violations. Train for 40 matched G8 updates per arm only if "
                      "the screen passes. Promote one endpoint only above 292/300 development with full links on "
                      "all 50 hard questions and at least 45 correct linked hard finals. Break ties by overall "
                      "accuracy, hard correct and then ordinary."))


if __name__ == "__main__":
    import sys
    kit = Path(sys.argv[1])
    historical_anchors(kit,HISTORY,ANCHORS)
    run_pair(kit,trainers_by_arm=factories(kit),**PLAN)
