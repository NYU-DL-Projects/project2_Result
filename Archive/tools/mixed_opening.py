"""Keep guided and native first choices paired within each group of eight."""
from functools import partial
import torch
from decision_credit import FirstDecisionCredit
from soft_zero_policy import soft_zero_trainer


class MixedOpening(FirstDecisionCredit):
    replay_native = None

    def audit_name(self, name, row):
        if name != "zero":
            return name
        return "zero_native" if row % 8 >= 4 else "zero_guided"

    def transform_choices(self, logits, wanted, rows, *, replay):
        guided, odds, target = self.adjusted(logits, wanted)
        indices = torch.as_tensor(rows, device=logits.device)
        if replay:
            if self.replay_native is None:
                raise ValueError("Missing draw assignment during GRPO replay")
            native = self.replay_native[indices]
        else:
            native = indices % 8 >= 4
        zero = wanted.eq(self.tokens["0"])
        use_native = native & zero
        if replay and logits.requires_grad:
            tally = self.audit.setdefault("replayed_zero_events", {"native": 0, "guided": 0})
            tally["native"] += int(use_native.sum())
            tally["guided"] += int((zero & ~native).sum())
        return (torch.where(use_native[:, None], logits.float(), guided), odds,
                torch.where(use_native, odds, target))


def mixed_trainer(audit, *, policy_type=MixedOpening):
    factory = partial(policy_type, temperature=8.0, decision_weight=16.0, audit=audit)

    def wrap(parent):
        guided = soft_zero_trainer(parent, strength=2.5, policy_type=factory, nonzero_only=True)

        class MixedTrainer(guided):
            def _generate_and_score_completions(self, inputs):
                if (len(inputs) != 32 or self.num_iterations != 1
                        or self.args.steps_per_generation != self.args.gradient_accumulation_steps
                        or self.num_generations != 8):
                    raise ValueError("Expected one on-policy update from four complete G8 groups")
                for start in range(0, len(inputs), 8):
                    if any(row["expression"] != inputs[start]["expression"] for row in inputs[start:start + 8]):
                        raise ValueError("Guided and native draws must belong to the same question")
                batch = super()._generate_and_score_completions(inputs)
                if batch["old_per_token_logps"] is not None or len(batch["advantages"]) != len(inputs):
                    raise ValueError("Unexpected extra replay or change in rollout size")
                # TRL shuffles its tensor dictionary before splitting it into gradient microbatches.
                slot = torch.arange(len(inputs), device=batch["advantages"].device) % 8
                batch["native_opening"] = slot >= 4
                if hasattr(self.soft_bias, "replay_slot"):
                    batch["exploration_slot"] = slot
                elif hasattr(self.soft_bias, "replay_hot"):
                    batch["explore_later_digits"] = (slot % 4) >= 2
                if hasattr(self.soft_bias, "opening_weights"):
                    batch["opening_weights"] = self.soft_bias.opening_weights(inputs, batch["completion_ids"])
                return batch

            def _compute_loss(self, model, inputs):
                self.soft_bias.replay_native = inputs["native_opening"]
                if "explore_later_digits" in inputs:
                    self.soft_bias.replay_hot = inputs["explore_later_digits"]
                if "exploration_slot" in inputs:
                    self.soft_bias.replay_slot = inputs["exploration_slot"]
                if "opening_weights" in inputs:
                    self.soft_bias.replay_opening_weights = inputs["opening_weights"]
                try:
                    return super()._compute_loss(model, inputs)
                finally:
                    self.soft_bias.replay_native = None
                    if "explore_later_digits" in inputs:
                        self.soft_bias.replay_hot = None
                    if "exploration_slot" in inputs:
                        self.soft_bias.replay_slot = None
                    if "opening_weights" in inputs:
                        self.soft_bias.replay_opening_weights = None

        return MixedTrainer
    return wrap
