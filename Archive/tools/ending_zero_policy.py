"""Sampling and policy likelihoods for the Q24 first-product grammar in GRPO."""
from collections import defaultdict
from unittest.mock import patch

import torch
from first_product import FirstProduct


def guided_logps(grammar, logits, tokens, ordinary):
    # Use the same legal next-token distribution for the policy gradient as for generation.
    # After the opening equation's equals sign, retain TRL's ordinary token likelihoods.
    by_state = defaultdict(list)
    for row, sequence in enumerate(tokens.tolist()):
        state = 0
        for col, token in enumerate(sequence):
            if state == grammar.free:
                break
            allowed = grammar.transitions[state]
            if token not in allowed:
                raise ValueError("Rollout token outside the first-product grammar")
            by_state[state].append((row, col, token))
            state = allowed[token]
    result = ordinary.clone()
    for state, entries in by_state.items():
        rows, cols, emitted = zip(*entries)
        legal = list(grammar.transitions[state])
        if len(legal) == 1:
            result[list(rows), list(cols)] = 0.0
        else:
            # Gather the few legal logits, without copying full vocabulary rows.
            device = logits.device
            ri = torch.tensor(rows, device=device)
            ci = torch.tensor(cols, device=device)
            menu = torch.tensor(legal, device=device)
            sub = logits[ri[:, None], ci[:, None], menu[None, :]].float()
            idx = torch.tensor([legal.index(t) for t in emitted], device=device)
            selected = sub.log_softmax(-1).gather(1, idx[:, None]).squeeze(1)
            result[ri, ci] = selected.to(result.dtype)
    return result


def guided_trainer(parent):
    from transformers import LogitsProcessorList
    from trl.trainer.utils import selective_log_softmax

    class EndingZeroTrainer(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.grammar = FirstProduct(self.processing_class, True)

        def _generate_and_score_completions(self, inputs):
            if self.accelerator.num_processes != 1 or self.use_vllm or self.beta != 0 or self.temperature != 1:
                raise ValueError("Expected the single-L4 T80 training settings")
            model = self.accelerator.unwrap_model(self.model)
            generate = model.generate
            calls = 0

            def generate_guided(input_ids, **kwargs):
                nonlocal calls
                calls += 1
                processor = self.grammar.processor(input_ids.shape[1])
                return generate(input_ids, logits_processor=LogitsProcessorList([processor]), **kwargs)

            with patch.object(model, "generate", generate_guided):
                batch = super()._generate_and_score_completions(inputs)
            if calls != 1:
                raise RuntimeError("The guidance must run once for the whole rollout batch")
            return batch

        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
            batch_size = batch_size or len(input_ids)
            chunks = []
            for ids, mask in zip(input_ids.split(batch_size), attention_mask.split(batch_size), strict=True):
                out = model(input_ids=ids, attention_mask=mask, logits_to_keep=logits_to_keep + 1)
                logits = out.logits[:, :-1, :][:, -logits_to_keep:] / self.temperature
                tokens = ids[:, -logits_to_keep:]
                ordinary = selective_log_softmax(logits, tokens)
                chunks.append(guided_logps(self.grammar, logits, tokens, ordinary))
            return torch.cat(chunks, dim=0)

    return EndingZeroTrainer
