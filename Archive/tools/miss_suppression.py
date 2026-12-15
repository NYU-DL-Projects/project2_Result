"""Ablate centered credit on entirely unsuccessful multiply–subtract groups."""
import json

ARMS = ('control', 'omit', 'negative')


def group_advantages(before, arm, eligible):
    """Keep an equal L1 norm in the negative-only comparison, including the quarter scale."""
    import torch
    if arm not in ARMS or before.ndim != 1 or before.numel() != 8 or not torch.isfinite(before).all():
        raise ValueError('Expected a policy and eight finite group advantages')
    if not eligible or arm == 'control':
        return before
    if arm == 'omit':
        return torch.zeros_like(before)
    spread = before - before.max()
    size = spread.abs().sum()
    if size.item() == 0:
        # Eight equal float32 rewards can leave a sub-0.001 normalized residual.
        if before.abs().max().item() > 1e-3:
            raise ValueError('Constant nonzero advantages would indicate a changed baseline')
        return torch.zeros_like(before)
    return spread * (before.abs().sum() / size)


def group_trainer(arm, labels, path, token_wrapper=None):
    from group_recipes import template_of
    from reward import parse_answer
    from soft_gate_pilot import HARD

    def wrap(base):
        parent = token_wrapper(base) if token_wrapper else base

        class MissSuppressionTrainer(parent):
            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                advantage = batch['advantages']
                if self.accelerator.num_processes != 1 or len(inputs) != 32 or len(advantage) != 32:
                    raise ValueError('Expected four entire G8 groups on one device')
                texts = self.processing_class.batch_decode(batch['completion_ids'], skip_special_tokens=True)
                after = advantage.clone()
                evidence = []
                for start in range(0, len(inputs), 8):
                    expr = inputs[start]['expression']
                    if any(row['expression'] != expr for row in inputs[start:start + 8]):
                        raise ValueError('GRPO group order changed')
                    predictions = [parse_answer(t) for t in texts[start:start + 8]]
                    eligible = template_of(expr) == HARD and labels[expr] not in predictions
                    group = advantage[start:start + 8]
                    applied = group_advantages(group, arm, eligible)
                    after[start:start + 8] = applied
                    evidence.append(dict(update=self.state.global_step + 1, expression=expr,
                                         predictions=predictions, eligible=eligible,
                                         before=group.tolist(), after=applied.tolist()))
                batch['advantages'] = after
                with path.open('a') as stream:
                    for row in evidence:
                        stream.write(json.dumps(row,separators=(',', ':')) + '\n')
                return batch
        return MissSuppressionTrainer
    return wrap
