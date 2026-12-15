"""Explore the first tens-product branch without masking alternatives or checking arithmetic."""
import math
import re
import torch


# Match decoded prefixes as the tokenizer may represent spaces in multiple ways.
PRODUCT = re.compile(r"([1-9][0-9]) *\* *([1-9])(0?)( *)(=?)\Z")


class BranchOdds:
    def __init__(self, tokenizer, strength, temperature=8.0, audit=None):
        if not math.isfinite(strength) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid branch odds settings")
        self.tokenizer = tokenizer
        self.strength = strength
        self.temperature = temperature
        self.limit = 12
        tokens = {}
        for part in ("0", " =", "=", " "):
            ids = tokenizer.encode(part, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids) != part:
                raise ValueError(f"Unsupported branch token {part!r}")
            tokens[part] = ids[0]
        self.tokens = tokens
        self.audit = {} if audit is None else audit

    def choice(self, prefix):
        if not 3 <= len(prefix) <= self.limit:
            return None
        text = self.tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
        match = PRODUCT.fullmatch(text)
        if match is None:
            return None
        _, _, zero, spaces, equals = match.groups()
        if not zero:
            return None if spaces or equals else ("zero", self.tokens["0"])
        if equals:
            return "space", self.tokens[" "]
        return "equals", self.tokens["=" if spaces else " ="]

    def adjusted(self, logits, wanted):
        local = logits.float()
        column = wanted[:, None]
        chosen = local.gather(1, column).squeeze(1)
        alternatives = local.scatter(1, column, float("-inf")).logsumexp(1)
        odds = chosen - alternatives
        target = odds / self.temperature + self.strength
        return local.scatter(1, column, (alternatives + target)[:, None]), odds, target

    def transform_choices(self, logits, wanted, rows, *, replay):
        return self.adjusted(logits, wanted)

    def audit_name(self, name, row):
        return name

    def processor(self, enabled, width, input_ids, scores):
        step = input_ids.shape[1] - width
        if not 3 <= step <= self.limit:
            return scores
        rows, events = [], []
        for i, prefix in enumerate(input_ids[:, width:].tolist()):
            event = self.choice(prefix) if enabled[i] else None
            if event is not None:
                rows.append(i)
                events.append(event)
        if not rows:
            return scores
        wanted = torch.tensor([token for _, token in events], device=scores.device)
        changed, before, after = self.transform_choices(scores[rows], wanted, rows, replay=False)
        out = scores.clone()
        out[rows] = changed.to(out.dtype)
        # Generation alone updates the audit. Replaying token likelihoods has no side effects.
        for row, (name, _), old, new in zip(rows, events, before.sigmoid().tolist(), after.sigmoid().tolist(), strict=True):
            stat = self.audit.setdefault(self.audit_name(name, row), dict(events=0, sum_native_probability=0., sum_sampling_probability=0.))
            stat["events"] += 1
            stat["sum_native_probability"] += old
            stat["sum_sampling_probability"] += new
        return out

    def logps(self, logits, tokens, ordinary, enabled):
        positions = []
        for row, sequence in enumerate(tokens[:, :self.limit + 1].tolist()):
            if enabled[row]:
                for col in range(3, len(sequence)):
                    event = self.choice(sequence[:col])
                    if event is not None:
                        positions.append((row, col, event[1]))
        if not positions:
            return ordinary
        rows, cols, wanted = zip(*positions)
        wanted = torch.tensor(wanted, device=logits.device)
        new, _, _ = self.transform_choices(logits[list(rows), list(cols)], wanted, rows, replay=True)
        emitted = tokens[list(rows), list(cols)]
        selected = new.log_softmax(1).gather(1, emitted[:, None]).squeeze(1)
        out = ordinary.clone()
        out[list(rows), list(cols)] = selected.to(out.dtype)
        return out
