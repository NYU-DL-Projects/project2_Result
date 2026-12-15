"""Give the first split decision more of the existing GRPO learning signal."""
import torch
from branch_odds import BranchOdds


class FirstDecisionCredit(BranchOdds):
    def __init__(self, tokenizer, strength, temperature=8.0, audit=None, decision_weight=16.0):
        super().__init__(tokenizer, strength, temperature, audit)
        self.decision_weight = decision_weight

    def logps(self, logits, tokens, ordinary, enabled):
        logps = super().logps(logits, tokens, ordinary, enabled)
        if not logps.requires_grad or self.decision_weight == 1:
            return logps
        weights = torch.ones_like(logps)
        row_weights = getattr(self, "replay_opening_weights", None)
        if row_weights is not None and len(row_weights) != len(weights):
            raise ValueError("Opening weights must follow the sampled completions")
        decision_count = 0
        for row, prefix in enumerate(tokens[:, :self.limit+1].tolist()):
            if not enabled[row]:
                continue
            for col in range(3, len(prefix)):
                event = self.choice(prefix[:col])
                if event is not None and event[0] == "zero":
                    weights[row, col] = self.decision_weight if row_weights is None else row_weights[row]
                    decision_count += 1
                    break
        # Sampling and clipping still use the true behavior-policy log probabilities.
        # Only the backward contribution at the binary choice changes.
        if decision_count:
            def scale(gradient):
                counter = self.audit.setdefault("first_choice_gradient", {"backward_calls": 0, "positions": 0})
                counter["backward_calls"] += 1
                counter["positions"] += decision_count
                return gradient * weights.to(gradient.dtype)
            logps.register_hook(scale)
        return logps
