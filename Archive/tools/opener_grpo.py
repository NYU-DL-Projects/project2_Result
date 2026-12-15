"""T87. Attribute a correct linked split's GRPO reward to the first branch decision."""
import json
from functools import partial
from pathlib import Path

from decision_credit import FirstDecisionCredit
from linked_credit import linked_credit
from mixed_panel_grpo import run_pair
from odds_grpo import rollout_trainer
from odds_screen import screen
from opening_signal import positive_contrast, split_premium
from retention_grpo import PLAN as RETENTION_PLAN
from reward_screen import advantages
from soft_zero_policy import soft_zero_trainer


def decision_trainer(audit):
    policy = partial(FirstDecisionCredit, decision_weight=16.0, temperature=8.0, audit=audit)
    return partial(soft_zero_trainer, strength=2.5, policy_type=policy, nonzero_only=True)


def screen_decision(adapter, rows, messages, rewards, log):
    reference = {"existing": linked_credit, "higher": split_premium}
    result = screen(adapter, rows, messages, reference, log)
    gold = {r["expression"]: int(r["answer"]) for r in rows}
    count = 0
    for line in (log / "frozen-screen.jsonl").read_text().splitlines():
        group = json.loads(line)
        adv = advantages(group["proposed"], group["group_weight"])
        question = group["expression"]
        count += positive_contrast(question, group["texts"], gold[question], adv)
    result.update(positive_branch_groups=count, passed=result["passed"] and count >= 8)
    return result


PLAN = dict(
    task="T87", parent_task="T86", feature="opening-credit",
    parent="12-07-02-32_D_grpo-reward-sampling-T86-fromT84-retain-chain",
    arm="carry-chain", weight="52b8209451459a9787aae7b5eb6031bf02742fff1ceb5a0855d491de9ad14d2f",
    counts=(12, 12, 12, 12, 12, 60), panel_seed=8701, train_seed=211,
    rewards={"uniform": split_premium, "first-choice": split_premium},
    trainers_by_arm={"uniform": rollout_trainer, "first-choice": decision_trainer},
    reward_screen=screen_decision, train_guidance=RETENTION_PLAN["train_guidance"],
    retention_run=RETENTION_PLAN["retention_run"],
    protocol="Both arms raise the reward for a correct source-matched linked split on a nonzero-ones "
             "second factor from 1.40 to 2.00. The treatment scales the backward GRPO contribution of "
             "the first trailing-zero decision by 16 for either sampled choice. Sampling, clipping, "
             "reward and all other token positions are matched. Before training, at least four of 16 "
             "fresh groups must give an additional scaled advantage of 0.1 to a newly credited draw, "
             "none may put a wrong final at or above a correct final, and eight must contain a correct "
             "linked split and favor the tens opener over the competing choice by 0.1 in mean advantage. "
             "Measure unassisted split openings and linked answers on 50 greedy development questions; "
             "repeat guided retention on the same 16 training expressions excluded from updates. "
             "Confirm a development score above 282/300 once on official validation, selecting by overall "
             "accuracy, then correct linked greedy finals, hard accuracy and control in that order.",
)

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
