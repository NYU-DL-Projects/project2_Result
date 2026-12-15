"""Add terminal-outcome credit at an informative next-token choice during on-policy GRPO."""
from collections import defaultdict


def first_branches(sequences, correct):
    """For each sampled path, report at most one real token, scored by sibling final success rates."""
    n = len(sequences)
    if len(correct) != n or any(x not in (0, 1) for x in correct):
        raise ValueError("One binary final-answer outcome is required for every rollout")
    decisions = []
    def visit(indices, depth):
        while len(indices) > 1:
            indices = [i for i in indices if depth < len(sequences[i])]
            hits = sum(correct[i] for i in indices)
            if hits in (0, len(indices)):
                return
            children = defaultdict(list)
            for i in indices:
                children[sequences[i][depth]].append(i)
            if len(children) == 1:
                depth += 1
                continue
            # Equal child and prefix rates carry no token preference, even in a mixed group.
            rates = {tok: sum(correct[i] for i in ix) for tok, ix in children.items()}
            if any(rates[tok] * len(indices) != hits * len(ix) for tok, ix in children.items()):
                for tok, ix in children.items():
                    decisions.append(dict(position=depth, token=tok, rows=ix, parent_rows=list(indices),
                                          weight=rates[tok] / len(ix) - hits / len(indices)))
                return
            for ix in children.values():
                visit(ix, depth + 1)
            return
    visit(list(range(n)), 0)
    return decisions


def clipped_branch_loss(logp, old_logp, positions, weights, low, high):
    """One PPO term per active trajectory. Unmarked draws contribute zero to the batch mean."""
    import torch
    index = positions.clamp(min=0)[:, None]
    new = logp.gather(1, index).squeeze(1)
    old = new.detach() if old_logp is None else old_logp.gather(1, index).squeeze(1)
    ratio = (new - old).exp()
    return -torch.minimum(ratio * weights, ratio.clamp(1-low, 1+high) * weights).mean()


def branch_trainer(trainer_type, tracker):
    import torch
    class BranchGRPOTrainer(trainer_type):
        def _generate_and_score_completions(self, inputs):
            start = len(tracker.records)
            batch = super()._generate_and_score_completions(inputs)
            records = tracker.records[start:]
            group = self.num_generations
            tokens = batch["completion_ids"]
            mask = batch["completion_mask"]
            if self.accelerator.num_processes != 1 or len(records)*group != tokens.shape[0]:
                raise RuntimeError("This experiment requires intact, ordered rollout groups on one L4")
            positions = [-1] * tokens.shape[0]
            weights = [0.] * tokens.shape[0]
            lengths = mask.sum(1).tolist()
            cpu_ids = tokens.tolist()
            for g, record in enumerate(records):
                offset = g * group
                seqs = [cpu_ids[i][:lengths[i]] for i in range(offset, offset+group)]
                # Audit ordering: every sequence in a reward group must share the question tokens.
                prompts = batch["prompt_ids"][offset:offset+group]
                if not torch.equal(prompts, prompts[:1].expand_as(prompts)):
                    raise ValueError("Rollout group contains multiple prompts")
                success = [int(reward == 1.) for reward in record["rewards"]]
                decisions = first_branches(seqs, success)
                record["branch_decisions"] = decisions
                for branch in decisions:
                    for i in branch["rows"]:
                        index = offset + i
                        if positions[index] != -1 or seqs[i][branch["position"]] != branch["token"]:
                            raise ValueError("Invalid branch membership")
                        positions[index] = branch["position"]
                        weights[index] = branch["weight"]
            # TRL shuffles and splits all tensors together after this method returns.
            batch["branch_positions"] = tokens.new_tensor(positions)
            batch["branch_weights"] = torch.tensor(weights, dtype=torch.float32, device=tokens.device)
            return batch

        def _get_per_token_logps(self, *args, **kwargs):
            logp = super()._get_per_token_logps(*args, **kwargs)
            if getattr(self, "_collecting_branch_logp", False) and logp.requires_grad:
                self._branch_logp = logp
            return logp

        def _compute_loss(self, model, inputs):
            if self.beta != 0 or self.args.delta is not None or self.args.use_liger_loss:
                raise ValueError("Branch credit requires the registered unclamped-ratio, zero-KL TRL setup")
            self._collecting_branch_logp = True
            self._branch_logp = None
            try:
                primary = super()._compute_loss(model, inputs)
                if self._branch_logp is None:
                    raise RuntimeError("The ordinary GRPO loss did not produce differentiable token log probabilities")
                extra = clipped_branch_loss(self._branch_logp, inputs["old_per_token_logps"],
                                            inputs["branch_positions"], inputs["branch_weights"],
                                            self.epsilon_low, self.epsilon_high)
                return primary + 0.5 * extra
            finally:
                self._collecting_branch_logp = False
                self._branch_logp = None
    return BranchGRPOTrainer
