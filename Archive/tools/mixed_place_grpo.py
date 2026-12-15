"""T89. Expose missing-zero errors and preserve successful chains in the same GRPO group."""
import json
from pathlib import Path
from mixed_opening import MixedOpening, mixed_trainer
from mixed_panel_grpo import run_pair
from odds_screen import screen
from place_grpo import PLAN as PLACE_PLAN
from place_value import linked_styles
from reward import parse_answer
from tens_place_reward import materially_demoted


def screen_mixed_place(adapter, rows, messages, rewards, log):
    stats = screen(adapter, rows, messages, rewards, log, policy_type=MixedOpening)
    groups = [json.loads(line) for line in (log / "frozen-screen.jsonl").read_text().splitlines()]
    gold = {row["expression"]: int(row["answer"]) for row in rows}
    coverage = 0
    for group in groups:
        q = group["expression"]
        coverage += any(parse_answer(t) == gold[q] and linked_styles(q, t, exact_place=True, split_factor="second")
                        for t in group["texts"])
    demoted = sum(materially_demoted(group) for group in groups)
    stats.update(demotion_groups=demoted, correct_linked_questions=coverage,
                 passed=(demoted >= 4 and stats["changed_preference_groups"] >= 1
                         and stats["exact_priority_violations"] == 0 and coverage >= 12))
    return stats


PLAN = dict(PLACE_PLAN, task="T89", feature="mixed-opening", audited_trainer=mixed_trainer,
            reward_screen=screen_mixed_place,
            train_guidance="4 guided and 4 native first-zero choices per G8, common guided punctuation",
            protocol="Use the original T88 panel, source and seed. In each G8 group the first four draws "
                     "use T87 opening guidance. The other four use native odds for the first zero. Both "
                     "use the same punctuation guidance, no token is forced, and shuffled GRPO replay "
                     "uses the recorded policy for each draw. Both arms retain the 16-fold opening "
                     "gradient and 2.00 correct-linked reward. Only the treatment adds the T88 penalty "
                     "of -0.75 on wrong finals with a written unscaled tens/ones pair. Start updates "
                     "only if four of 16 fresh groups materially demote an offending draw by at least "
                     "0.10 scaled advantage, at least one preference changes, every correct final "
                     "outranks wrong finals, and 12 of 16 groups retain a correct linked split. "
                     "Compare all 300 unconstrained greedy development outputs, missing-zero failures "
                     "and correct nontrivial linked splits. Recheck both endpoints using the original "
                     "guided sampler on 16 reference questions excluded from updates. Confirm the "
                     "best development endpoint once on official validation if it exceeds 282/300. "
                     "Break ties by correct linked finals, hard accuracy and then control.")

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
