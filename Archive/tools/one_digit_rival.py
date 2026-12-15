"""Explore one plausible rival digit per designated draw, using only the sampled policy."""
import math
import torch

from later_digit_sampler import ResultDigits
from mixed_opening import MixedOpening


class OneDigitRival(ResultDigits):
    replay_slot = None
    # Two of four draws in each opening channel explore. These specify the emitted
    # equals sign and the number of result digits already written at the decision.
    targets = {2: (3, 0), 3: (4, 1), 6: (3, 1), 7: (4, 0)}

    def selected_positions(self, window, equal_count, slots, enabled, digit_ids):
        after_equals = self.window_mask(window, digit_ids)
        # The last non-digit must be the space after '='. Only digits following
        # that space count toward the selected result position.
        is_digit = torch.isin(window, digit_ids)
        indices = torch.arange(window.shape[-1], device=window.device)
        last_non_digit = torch.where(is_digit, -1, indices).amax(-1)
        digit_count = window.shape[-1] - 1 - last_non_digit
        selected = torch.zeros_like(after_equals)
        for slot, (equation, written) in self.targets.items():
            selected |= (slots == slot) & (equal_count == equation) & (digit_count == written)
        return selected & enabled & after_equals

    def rival_logits(self, digits):
        # Preserve the combined probability of the top two digits, every other
        # digit and every non-digit. The ordering and probabilities remain learned.
        best, indices = digits.topk(2, dim=-1)
        gap = best[..., 0] - best[..., 1]
        credible = gap <= math.log(1000.0)
        flat = best / 8.0
        adjusted = flat + best.logsumexp(-1, keepdim=True) - flat.logsumexp(-1, keepdim=True)
        return digits.scatter(-1, indices, adjusted), credible

    def processor(self, enabled, width, input_ids, scores):
        ordinary = MixedOpening.processor(self, enabled, width, input_ids, scores)
        emitted = input_ids[:, width:]
        if emitted.shape[1] < 2:
            return ordinary
        device = scores.device
        slots = torch.arange(len(scores), device=device) % 8
        digits = torch.tensor(self.digit_ids, device=device)
        equal_count = (emitted.eq(self.tokens["="]) | emitted.eq(self.tokens[" ="])).sum(1)
        position = self.selected_positions(emitted[:, -8:], equal_count, slots,
                                           torch.as_tensor(enabled, device=device), digits)
        if not position.any():
            return ordinary
        raw = ordinary[:, digits].float()
        adjusted, credible = self.rival_logits(raw)
        mask = position & credible
        metrics = self.audit.setdefault("one_rival", {"considered": 0, "events": 0, "visible_events": 0})
        metrics["considered"] += int(position.sum())
        metrics["events"] += int(mask.sum())
        if not mask.any():
            return ordinary
        distance = (raw[mask].softmax(-1) - adjusted[mask].softmax(-1)).abs().sum(-1) / 2
        metrics["visible_events"] += int((distance >= .10).sum())
        output = ordinary.clone()
        output[:, digits] = torch.where(mask[:, None], adjusted, raw).to(ordinary.dtype)
        return output

    def logps(self, logits, tokens, ordinary, enabled):
        result = MixedOpening.logps(self, logits, tokens, ordinary, enabled)
        if self.replay_slot is None:
            raise ValueError("Missing original sampling slot in GRPO replay")
        digits = torch.tensor(self.digit_ids, device=logits.device)
        padded = torch.nn.functional.pad(tokens, (8, 0), value=-1)
        windows = padded.unfold(1, 8, 1)[:, :tokens.shape[1]]
        equals = (tokens.eq(self.tokens["="]) | tokens.eq(self.tokens[" ="])).cumsum(1)
        previous = torch.nn.functional.pad(equals[:, :-1], (1, 0))
        position = self.selected_positions(windows, previous, self.replay_slot[:, None],
                                           torch.as_tensor(enabled, device=logits.device)[:, None], digits)
        raw = logits.index_select(-1, digits).float()
        adjusted, credible = self.rival_logits(raw)
        chosen = tokens[:, :, None].eq(digits)
        delta = ((adjusted - raw) * chosen).sum(-1)
        return result + (delta * (position & credible)).to(result.dtype)
