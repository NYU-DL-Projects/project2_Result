"""Redistribute existing negative GRPO credit among competing sampled terminal answers."""
from collections import Counter
from random import Random
import json

ARMS = ("ordinary", "shuffle", "rival")
FRACTION = 0.50
SEED = 8713


def redistribute(predictions, label, invalid, before, mode, is_target, random):
    import torch
    if len(predictions) != 8 or before.shape != (8,) or mode not in ARMS or not torch.isfinite(before).all():
        raise ValueError("Expected one finite G8 group and a known policy")
    wrong = [i for i, p in enumerate(predictions) if p not in (label, invalid)]
    frequencies = Counter(predictions[i] for i in wrong)
    mixed = label in predictions and len(frequencies) >= 2
    if not is_target or not mixed or min(frequencies.values()) == max(frequencies.values()):
        return before, [], []
    highest = max(frequencies.values())
    modes = [i for i in wrong if frequencies[predictions[i]] == highest]
    if mode == "ordinary":
        return before, modes, []
    selected = modes if mode == "rival" else sorted(random.sample(wrong, len(modes)))
    if before[wrong].max().item() >= 0 or not torch.allclose(before[wrong], before[wrong[0]].expand(len(wrong))):
        raise ValueError("Mixed groups must assign equal negative binary-outcome advantages to parsed wrong draws")
    after = before.clone()
    mass = before[wrong].sum()
    after[wrong] *= (1 - FRACTION)
    after[selected] += FRACTION * mass / len(selected)
    return after, modes, selected


def rival_trainer(mode, labels, path):
    from group_recipes import template_of
    from reward import parse_answer, INVALID
    from soft_gate_pilot import HARD

    def wrap(parent):
        class RivalTrainer(parent):
            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                if self.accelerator.num_processes != 1 or len(inputs) != 32:
                    raise ValueError("Expected four G8 groups on one device")
                predictions = [parse_answer(t) for t in self.processing_class.batch_decode(
                    batch["completion_ids"], skip_special_tokens=True
                )]
                if not hasattr(self, "_rival_random"):
                    self._rival_random = Random(SEED)
                advantage = batch["advantages"]
                after = advantage.clone()
                logs = []
                for first in range(0, 32, 8):
                    expr = inputs[first]["expression"]
                    if any(row["expression"] != expr for row in inputs[first:first+8]):
                        raise ValueError("The reward grouping changed")
                    prior = advantage[first:first+8]
                    result, modes, selected = redistribute(
                        predictions[first:first+8], labels[expr], INVALID, prior, mode,
                        template_of(expr) == HARD, self._rival_random
                    )
                    after[first:first+8] = result
                    logs.append(dict(update=self.state.global_step+1, expression=expr, before=prior.tolist(),
                                     after=result.tolist(), modes=modes, selected=selected))
                batch["advantages"] = after
                with path.open("a") as fp:
                    for row in logs:
                        fp.write(json.dumps(row, separators=(",",":")) + "\n")
                return batch
        return RivalTrainer
    return wrap
