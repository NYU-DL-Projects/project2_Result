"""Protect the opening from the extra terminal gradient when every draw chose that opening."""
from opening_signal import opening_choice, split_premium
from group_recipes import template_of, TEMPLATES
from mixed_opening import MixedOpening
from reward_screen import advantages
from reward import parse_answer
from place_value import linked_styles


def unanimous_split(q, texts):
    return (template_of(q) == TEMPLATES[-1] and not q.split()[2].endswith("0")
            and len(texts) == 8 and all(opening_choice(q, t) is True for t in texts))


class OpeningProbe(MixedOpening):
    """Record the native and actual sampling probabilities at the emitted zero decision."""
    def processor(self, enabled, width, input_ids, scores):
        if input_ids.shape[1] == width:
            self.audit.setdefault("opening_batches", []).append([None] * len(input_ids))
        self._prefix = input_ids[:, width:]
        try:
            return super().processor(enabled, width, input_ids, scores)
        finally:
            self._prefix = None

    def transform_choices(self, logits, wanted, rows, *, replay):
        modified, before, after = super().transform_choices(logits, wanted, rows, replay=replay)
        if not replay:
            batch = self.audit["opening_batches"][-1]
            for row, token, old, new in zip(rows, wanted.tolist(), before.sigmoid().tolist(),
                                             after.sigmoid().tolist(), strict=True):
                if token == self.tokens["0"]:
                    if batch[row] is not None:
                        raise ValueError("More than one first-zero opportunity in the same completion")
                    batch[row] = dict(native=old, sampled=new, prefix=self._prefix[row].tolist())
        return modified, before, after


def opening_pressure(q, texts, label, events):
    """Coefficient on the log-odds of a zero. Each channel has its own behavior policy."""
    if not unanimous_split(q,texts) or any(e is None for e in events):
        return None
    hits = sum(parse_answer(t) == label for t in texts)
    rewards = [split_premium(q,t,label) for t in texts]
    centered = advantages(rewards, 1.0 if 0 < hits < 8 else .25)
    # Require identical generated token IDs for the common prefix. Use each draw's
    # measured probabilities rather than a run-average estimate of the gradient.
    if len({tuple(e["prefix"]) for e in events}) != 1:
        return None
    return 15 * sum(a * (1 - event["sampled"]) / (8 if idx < 4 else 1)
                    for idx, (a, event) in enumerate(zip(centered,events,strict=True)))


class UnanimousOpening(MixedOpening):
    replay_opening_weights = None

    def sampled_head(self, sequence):
        for col in range(3, min(self.limit + 1, len(sequence))):
            event = self.choice(sequence[:col])
            if event is not None and event[0] == "zero":
                return tuple(sequence[:col]) if sequence[col] == self.tokens["0"] else None
        return None

    def opening_weights(self, inputs, ids):
        import torch
        texts = self.tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        heads = [self.sampled_head(row) for row in ids[:, :self.limit+1].tolist()]
        values = []
        groups = 0
        for start in range(0, len(texts), 8):
            end = start + 8
            q = inputs[start]["expression"]
            if any(row["expression"] != q for row in inputs[start:end]) or end > len(texts):
                raise ValueError("Expected a complete group of eight for the same question")
            group = set(heads[start:end])
            shared = (len(group) == 1 and None not in group and unanimous_split(q, texts[start:end]))
            values.extend([1.0 if shared else self.decision_weight] * 8)
            groups += shared
        self.audit.setdefault("unanimous_groups_by_update", []).append(groups)
        return torch.tensor(values, device=ids.device, dtype=torch.float32)


def summarize_probe(rows, groups, batches):
    if sum(map(len,batches)) != len(rows) * 8:
        raise ValueError("Missing opening probability records")
    flat = [event for batch in batches for event in batch]
    pressures = []
    coverage = 0
    for i,(row,g) in enumerate(zip(rows,groups,strict=True)):
        q, label = row["expression"], int(row["answer"])
        if q != g["expression"]:
            raise ValueError("Opening probe question order changed")
        events = flat[8*i:8*(i+1)]
        for j,event in enumerate(events):
            if event is not None and j>=4 and event["native"]!=event["sampled"]:
                raise ValueError("The native opening channel was altered")
        pressures.append(opening_pressure(q,g["texts"],label,events))
        coverage += any(parse_answer(t)==label and linked_styles(q,t,exact_place=True,split_factor="second")
                        for t in g["texts"])
    material = sum(v is not None and abs(v)>=.02 for v in pressures)
    downward = sum(v is not None and v<=-.02 for v in pressures)
    return dict(pressures=pressures, material_groups=material, downward_groups=downward,
                correct_linked_questions=coverage)
