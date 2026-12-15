"""Compare a missing-place penalty against the T87 reward from its first-choice endpoint."""
import json
from pathlib import Path
from mixed_panel_grpo import run_pair
from odds_screen import screen
from opener_grpo import PLAN as OPENER_PLAN, decision_trainer
from opening_signal import split_premium
from tens_place_reward import materially_demoted, place_reward


def screen_place(adapter, rows, messages, rewards, log):
    stats = screen(adapter, rows, messages, rewards, log)
    groups = [json.loads(line) for line in (log / "frozen-screen.jsonl").read_text().splitlines()]
    count = sum(materially_demoted(group) for group in groups)
    stats.update(demotion_groups=count, passed=(count >= 4 and stats["changed_preference_groups"] >= 1
                                                and stats["exact_priority_violations"] == 0))
    return stats


PLAN = dict(
    task="T88", parent_task="T87", feature="tens-place",
    parent="12-07-02-47_D_grpo-reward-sampling-T87-fromT86-opening-credit",
    arm="first-choice", weight="c5a65429773645dc47e4853ae41cac339ae5efb9e6b0a5d150833c81957fe3ca",
    counts=(12, 12, 12, 12, 12, 60), panel_seed=8801, train_seed=223,
    rewards={"control": split_premium, "tens-place": place_reward},
    audited_trainer=decision_trainer, train_guidance=OPENER_PLAN["train_guidance"],
    retention_run=OPENER_PLAN["retention_run"], reward_screen=screen_place,
    protocol="Both arms retain T87's 16-fold opening decision credit and 2.00 reward for an exact "
             "nontrivial linked split. For wrong finals only, the treatment scores -0.75 when a written "
             "product with the original first factor and the bare tens digit is followed by a product "
             "with that factor and the ones digit, with no tens-place product anywhere. Either operand "
             "order is accepted. Every intermediate result is treated as text. The penalty also covers "
             "a zero ones digit. Training guidance continues to apply only to a nonzero ones digit. "
             "Screen 16 fresh G8 training groups before optimization. Require at least four groups with "
             "a demoted draw losing at least 0.10 scaled advantage, one changed within-group preference "
             "and zero incorrect-final priority violations. Compare 300 unconstrained greedy outputs, "
             "nontrivial linked split coverage and final accuracy on the 47 eligible hard questions, "
             "and guided retention on 16 training reference expressions excluded from updates. "
             "Confirm a development score above 282/300 once on official validation. Choose by overall "
             "accuracy, correct linked finals, hard accuracy and control in that order.",
)

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
