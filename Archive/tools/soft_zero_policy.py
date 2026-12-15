"""Optional first-product punctuation and trailing-zero logit bias for hard training draws."""
import math
import re
from unittest.mock import patch
import torch

class FirstProductBias:
    def __init__(self, tokenizer, strength):
        self.strength = strength
        values = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
        if not all(len(ids) == 1 for ids in values):
            raise ValueError("The policy requires single-token digits")
        self.digits = {ids[0] for ids in values}
        self.zero = values[0][0]
        self.times = tokenizer.encode(" * ", add_special_tokens=False)
        equals = tokenizer.encode(" = ", add_special_tokens=False)
        self.tail = [self.zero, *equals]
        self.start = 2 + len(self.times) + 1
        self.end = self.start + len(self.tail)
        if (len(self.digits) != 10 or tokenizer.decode(self.times) != " * "
                or tokenizer.decode(equals) != " = " or not math.isfinite(strength)):
            raise ValueError("Unsupported training-time bias")

    def next_token(self, prefix):
        step = len(prefix) - self.start
        if not 0 <= step < len(self.tail):
            return None
        if (prefix[0] not in self.digits or prefix[1] not in self.digits
                or prefix[2:self.start-1] != self.times or prefix[self.start-1] not in self.digits
                or prefix[self.start-1] == self.zero or prefix[self.start:] != self.tail[:step]):
            return None
        return self.tail[step]

    def processor(self, enabled, width, input_ids, scores):
        step = input_ids.shape[1] - width
        if not self.start <= step < self.end:
            return scores
        if len(enabled) != len(scores):
            raise ValueError("Question mask does not match generated batch")
        rows = []
        tokens = []
        for i, prefix in enumerate(input_ids[:, width:].tolist()):
            token = self.next_token(prefix) if enabled[i] else None
            if token is not None:
                rows.append(i)
                tokens.append(token)
        if rows:
            scores = scores.clone()
            scores[rows, tokens] += self.strength
        return scores

    def logps(self, logits, tokens, ordinary, enabled):
        positions = []
        for row, prefix in enumerate(tokens[:, :self.end].tolist()):
            if enabled[row]:
                for col in range(self.start, min(len(prefix), self.end)):
                    token = self.next_token(prefix[:col])
                    if token is not None:
                        positions.append((row, col, token))
        if not positions:
            return ordinary
        rows, cols, favored = zip(*positions)
        local = logits[list(rows), list(cols)].float()
        wanted = torch.tensor(favored, device=local.device)
        prob = local.log_softmax(-1).gather(1, wanted[:, None]).squeeze(1).exp()
        emitted = tokens[list(rows), list(cols)]
        delta = emitted.eq(wanted).float() * self.strength - torch.log1p(prob * math.expm1(self.strength))
        updated = ordinary.clone()
        updated[list(rows), list(cols)] = (ordinary[list(rows), list(cols)].float() + delta).to(ordinary.dtype)
        return updated


def soft_zero_trainer(parent, strength, policy_type=FirstProductBias, nonzero_only=False):
    from transformers import LogitsProcessorList
    from trl.trainer.utils import selective_log_softmax
    ones = "[1-9]" if nonzero_only else "[0-9]"
    expression = re.compile(r"[1-9][0-9] \* [1-9]" + ones + r" - [1-9][0-9]")
    prompt = re.compile("Calculate " + expression.pattern + r"\. Use standard order")

    class SoftZeroTrainer(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.soft_bias = policy_type(self.processing_class, strength)

        def hard_mask(self, prompts):
            texts = self.processing_class.batch_decode(prompts, skip_special_tokens=True)
            return [bool(prompt.search(text)) for text in texts]

        def _generate_and_score_completions(self, inputs):
            if self.accelerator.num_processes != 1 or self.use_vllm or self.temperature != 1 or self.beta != 0:
                raise ValueError("Unexpected training configuration")
            model = self.accelerator.unwrap_model(self.model)
            generate = model.generate

            def soft_generate(input_ids, **kwargs):
                enabled = self.hard_mask(input_ids)
                expected = [bool(expression.fullmatch(row["expression"])) for row in inputs]
                if enabled != expected:
                    raise ValueError("The decoded prompts and rollout expressions disagree")
                width = input_ids.shape[1]

                def bias(input_ids, scores):
                    return self.soft_bias.processor(enabled, width, input_ids, scores)

                return generate(input_ids, logits_processor=LogitsProcessorList([bias]), **kwargs)

            with patch.object(model, "generate", soft_generate):
                return super()._generate_and_score_completions(inputs)

        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
            size = batch_size or len(input_ids)
            chunks = []
            for ids, mask in zip(input_ids.split(size), attention_mask.split(size), strict=True):
                out = model(input_ids=ids, attention_mask=mask, logits_to_keep=logits_to_keep + 1)
                logits = out.logits[:, :-1, :][:, -logits_to_keep:]
                tokens = ids[:, -logits_to_keep:]
                ordinary = selective_log_softmax(logits, tokens)
                enabled = self.hard_mask(ids[:, :-logits_to_keep])
                chunks.append(self.soft_bias.logps(logits, tokens, ordinary, enabled))
            return torch.cat(chunks, dim=0)

    return SoftZeroTrainer
