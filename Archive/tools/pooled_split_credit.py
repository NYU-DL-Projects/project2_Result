"""Contrast sampled digits across four simultaneous G8 groups for a single question."""
from collections import defaultdict

import torch

from group_recipes import TEMPLATES, template_of
from linked_outcome import digit_suffix
from place_value import linked_styles
from reward import parse_answer
from written_digit_forks import result_digits, fork_positions


def beyond_quartets(question, groups, label):
    if len(groups) != 4 or any(len(group) != 8 for group in groups):
        raise ValueError("A pooled update requires four groups of eight")
    deltas = [0.] * 32
    positions = [set() for _ in deltas]
    if template_of(question) != TEMPLATES[-1] or question.split()[2].endswith("0"):
        return deltas, positions
    local = [any(fork_positions(question, group, label)[0]) for group in groups]
    if all(local):
        return deltas, positions

    choices = defaultdict(list)
    hits = []
    for i, text in enumerate(text for group in groups for text in group):
        hits.append(parse_answer(text) == label)
        if linked_styles(question, text, exact_place=True, split_factor="second"):
            for ordinal, (prefix, digit) in result_digits(text).items():
                choices[prefix].append((i, ordinal, digit))
    # A pair must take different actions after an identical written prefix and
    # finish with opposite outcomes. At least one G8 lacked local fork credit.
    for branch in choices.values():
        if len({digit for _, _, digit in branch}) < 2:
            continue
        for i, ordinal, digit in branch:
            competing = any(j // 8 != i // 8 and digit != other and hits[i] != hits[j]
                            and not (local[i // 8] and local[j // 8]) for j, _, other in branch)
            if competing:
                positions[i].add(ordinal)
    participating = [i for i, selected in enumerate(positions) if selected]
    if participating:
        success_rate = sum(hits[i] for i in participating) / len(participating)
        for i in participating:
            deltas[i] = 2 * (hits[i] - success_rate)
    return deltas, positions


def combined_terms(base_delta, base_weights, extra_delta, extra_weights):
    extra = base_delta.new_tensor(extra_delta)
    if ((base_delta * extra) < 0).any():
        raise ValueError("Credits assigned to a draw must agree with its final outcome")
    signed = base_weights * base_delta[:, None] + extra_weights * extra[:, None]
    merged = base_delta + extra
    active = merged != 0
    weights = torch.zeros_like(signed)
    weights[active] = signed[active] / merged[active, None]
    if not torch.allclose(weights.sum(1), active.float() * 8., atol=1e-5):
        raise ValueError("Unexpected merged token-credit mass")
    return merged, weights


def pool_trainer(factory, audit, *, apply):
    def build(parent):
        class PoolTrainer(factory(parent)):
            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                question = inputs[0]["expression"]
                if any(row["expression"] != question for row in inputs):
                    return batch
                ids = batch["completion_ids"]
                if len(inputs) != 32 or len(ids) != 32:
                    raise ValueError("A target update requires 32 current-policy draws")
                texts = self.processing_class.batch_decode(
                    ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                groups = [texts[i:i + 8] for i in range(0, 32, 8)]
                delta, positions = beyond_quartets(question, groups, self.training_labels[question])
                base_weights = batch["suffix_digits"]
                weights = torch.zeros_like(base_weights)
                digit_mask = digit_suffix(ids, batch["completion_mask"], self.digit_ids, self.equals_ids)
                for i, ordinals in enumerate(positions):
                    if not ordinals:
                        continue
                    indices = digit_mask[i].nonzero().flatten()
                    digits = [int(c) for c in texts[i].partition("=")[2] if c in "0123456789"]
                    expected = self.digit_ids[self.digit_ids.new_tensor(digits)]
                    if not torch.equal(ids[i, indices], expected):
                        raise ValueError("Decoded and sampled digit ordinals differ")
                    weights[i, indices[sorted(ordinals)]] = 8. / len(ordinals)
                merged, merged_weights = combined_terms(batch["suffix_delta"], base_weights, delta, weights)
                audit.setdefault("pooled_targets", []).append(dict(
                    update=int(self.state.global_step) + 1, expression=question, applied=apply,
                    positive=sum(x > 0 for x in delta), negative=sum(x < 0 for x in delta),
                    positions=sum(map(len, positions)),
                    new_replay_positions=int((merged_weights.ne(0) & base_weights.eq(0)).sum())))
                if apply:
                    batch["suffix_delta"], batch["suffix_digits"] = merged, merged_weights
                return batch
        return PoolTrainer
    return build
