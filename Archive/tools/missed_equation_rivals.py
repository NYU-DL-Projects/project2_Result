"""Explore one written equation per designated draw, solely on frozen-parent training errors."""
from functools import partial

import torch

from greedy_rescue import rescue_weights
from linked_outcome import suffix_trainer
from mixed_opening import MixedOpening
from one_digit_rival import OneDigitRival


class EquationRival(OneDigitRival):
    # Other slots retain the ordinary distribution. The original guided/native split stays active.
    equation_by_slot = {2: 1, 3: 2, 6: 3, 7: 4}
    rollout_errors = None

    def selected_positions(self, window, equal_count, slots, enabled, digit_ids):
        if window.ndim == 2 and self.rollout_errors is not None:
            if len(self.rollout_errors) != len(enabled):
                raise ValueError("The frozen error mask must match the generation batch")
            enabled = enabled & torch.as_tensor(self.rollout_errors, device=enabled.device)
        positions = torch.zeros_like(equal_count, dtype=torch.bool)
        for slot, equation in self.equation_by_slot.items():
            positions |= (slots == slot) & (equal_count == equation)
        return positions & enabled & self.window_mask(window, digit_ids)


def matched_trainers(kit, misses):
    def create(audit, *, explore):
        policy = EquationRival if explore else MixedOpening
        create_trainer = suffix_trainer(audit, active=True, kit=kit, sampling_policy=policy,
                                        credit_positions=partial(rescue_weights,misses=misses,audit=audit))
        if not explore:
            return create_trainer

        def wrap(parent):
            class ScopedTrainer(create_trainer(parent)):
                def _generate_and_score_completions(self, inputs):
                    mask = [row["expression"] in misses for row in inputs]
                    self.soft_bias.rollout_errors = mask
                    try:
                        batch = super()._generate_and_score_completions(inputs)
                    finally:
                        self.soft_bias.rollout_errors = None
                    slots = batch["exploration_slot"]
                    enabled = torch.tensor(mask,device=slots.device)
                    batch["exploration_slot"] = slots.masked_fill(~enabled, -1)
                    audit.setdefault("error_questions_by_update",[]).append(
                        [row["expression"] for row in inputs[::8] if row["expression"] in misses])
                    return batch
            return ScopedTrainer
        return wrap
    return {"ordinary":partial(create,explore=False),"rival":partial(create,explore=True)}
