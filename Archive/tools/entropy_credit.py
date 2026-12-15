"""Redirect part of the existing GRPO gradient to uncertain generated positions."""
import json
from math import ceil

FRACTION = 0.20
CONCENTRATION = 0.50
RANDOM_SEED = 200317


def token_weights(entropy, mode, generator):
    """Return length-preserving weights and chosen zero-based indices for one valid completion."""
    import torch
    if entropy.ndim != 1 or entropy.numel() == 0 or not torch.isfinite(entropy).all():
        raise ValueError('One finite entropy is required per generated token')
    length = entropy.numel()
    count = ceil(length * FRACTION)
    if mode == 'entropy':
        selected = torch.argsort(entropy, descending=True, stable=True)[:count]
    elif mode == 'random':
        selected = torch.randperm(length, generator=generator, device='cpu')[:count].to(entropy.device)
    elif mode == 'control':
        return torch.ones_like(entropy), []
    else:
        raise ValueError(f'Unknown position policy {mode}')
    weights = torch.full_like(entropy, 1.0-CONCENTRATION)
    weights[selected] += CONCENTRATION*length/count
    return weights, sorted(selected.tolist())


def token_entropies(logits, temperature):
    """Exact entropy across the vocabulary; bound peak temporary memory on the L4."""
    import torch
    with torch.no_grad():
        values = []
        for chunk in logits.detach().split(16):
            logp = (chunk.float() / temperature).log_softmax(dim=-1)
            values.append(-(logp.exp()*logp).sum(dim=-1))
        return torch.cat(values)


def position_trainer(mode, path, *, choose_weights=None):
    import torch
    from group_recipes import template_of
    from soft_gate_pilot import HARD

    def wrap(parent_type):
        class PositionTrainer(parent_type):
            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                device = batch['completion_ids'].device
                if len(inputs) != batch['completion_ids'].shape[0] or self.accelerator.num_processes != 1:
                    raise RuntimeError('Expected intact single-device completion groups')
                batch['hard_positions'] = torch.tensor([template_of(row['expression']) == HARD for row in inputs], device=device)
                # Carries the source index through TRL's shuffle for the audit; never enters the model.
                batch['rollout_index'] = torch.arange(len(inputs), device=device)
                return batch

            def _compute_loss(self, model, inputs):
                if self.beta != 0 or self.args.use_liger_loss:
                    raise RuntimeError('Expected the pinned BNPO, zero-KL loss')
                self._position_batch = inputs
                self._position_hooks = 0
                try:
                    result = super()._compute_loss(model, inputs)
                    if self._position_hooks != 1:
                        raise RuntimeError('Expected exactly one GRPO backward-weight hook per microbatch')
                    return result
                finally:
                    self._position_batch = None

            def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
                batch = getattr(self, '_position_batch', None)
                if batch is None or not torch.is_grad_enabled():
                    return super()._get_per_token_logps(model,input_ids,attention_mask,logits_to_keep,batch_size)
                if batch_size is not None and batch_size < input_ids.shape[0]:
                    raise RuntimeError('Unexpected chunked differentiable policy forward')
                if not hasattr(self, '_mask_rng'):
                    self._mask_rng = torch.Generator(device='cpu').manual_seed(RANDOM_SEED)
                masks = batch['completion_mask'].bool()
                lengths = masks.sum(-1).tolist()
                flags = batch['hard_positions'].tolist()
                indices = batch['rollout_index'].tolist()
                weights = torch.ones_like(masks, dtype=torch.float32)
                records = []
                calls = 0
                def collect(module, args, out):
                    nonlocal calls
                    calls += 1
                    # Position j is scored by logits for the preceding token, exactly as in TRL 0.18.1.
                    logits = out.logits[:, :-1, :][:, -logits_to_keep:, :]
                    if logits.shape[:2] != masks.shape or not torch.equal(masks,torch.arange(logits_to_keep,device=masks.device)[None,:] < masks.sum(-1)[:,None]):
                        raise ValueError('Unexpected alignment of generated tokens and policy logits')
                    for i,(active,n) in enumerate(zip(flags,lengths,strict=True)):
                        if not active or n == 0:
                            continue
                        entropy = token_entropies(logits[i,:n], self.temperature)
                        ids = batch['completion_ids'][i,:n].tolist()
                        tokens = self.processing_class.convert_ids_to_tokens(ids)
                        if choose_weights is None:
                            w, chosen = token_weights(entropy, mode, self._mask_rng)
                        else:
                            w, chosen = choose_weights(tokens, entropy, mode)
                        if abs(w.sum().item()-n)>1e-4:
                            raise RuntimeError('Sum of token weights changed')
                        weights[i,:n] = w
                        records.append(dict(update=self.state.global_step+1,rollout_index=indices[i],
                                            tokens=tokens,entropy=entropy.tolist(),
                                            selected=chosen,advantage=batch['advantages'][i].item()))
                hook = model.register_forward_hook(collect)
                try:
                    logps = super()._get_per_token_logps(model,input_ids,attention_mask,logits_to_keep,batch_size)
                finally:
                    hook.remove()
                if calls != 1 or not logps.requires_grad or logps.shape != weights.shape:
                    raise RuntimeError('Token-weight alignment failed')
                if mode != 'control':
                    logps.register_hook(lambda grad:grad*weights.to(dtype=grad.dtype))
                self._position_hooks += 1
                if records:
                    with path.open('a') as stream:
                        for rec in records:
                            stream.write(json.dumps(rec,separators=(',',':'))+'\n')
                return logps
        return PositionTrainer
    return wrap
