"""Use the supplied final outcome to contrast continuations of the same written split strategy."""
from group_recipes import TEMPLATES, template_of
from place_value import linked_styles
from reward import parse_answer


def linked_outcomes(question, texts, label):
    """Extra final-outcome advantage. Intermediate numbers are opaque written identifiers."""
    if len(texts) != 8:
        raise ValueError("Expected one group of eight")
    if template_of(question) != TEMPLATES[-1] or question.split()[2][-1] == "0":
        return [0.0] * len(texts)
    linked = [i for i, text in enumerate(texts) if
              linked_styles(question, text, exact_place=True, split_factor="second")]
    wins = {i: int(parse_answer(texts[i]) == label) for i in linked}
    if len(set(wins.values())) != 2:
        return [0.0] * len(texts)
    baseline = sum(wins.values()) / len(wins)
    return [2.0 * (wins[i] - baseline) if i in wins else 0.0 for i in range(len(texts))]


def digit_suffix(ids, active, digit_ids, equals_ids):
    """Choose emitted digit tokens after the first equals. No operand or result is supplied."""
    import torch
    equals = torch.isin(ids, equals_ids)
    return torch.isin(ids, digit_ids) & (equals.cumsum(1) > 0) & active.bool()


def extra_loss(logps, deltas, digit_mask, completion_mask):
    # This single on-policy update uses BNPO and beta=0. The detached baseline leaves the
    # reported forward loss unchanged, while adding the final-outcome credit on matched digits.
    shift = (logps - logps.detach()) * deltas[:, None] * digit_mask
    return -shift.sum() / completion_mask.sum().clamp(min=1.0)


def suffix_trainer(audit, *, active, kit, credit_positions=None, sampling_policy=None):
    from group_workflow import read_rows
    from mixed_opening import mixed_trainer
    import torch

    sampling = mixed_trainer(audit, policy_type=sampling_policy) if sampling_policy else mixed_trainer(audit)
    def wrap(parent):
        class SuffixTrainer(sampling(parent)):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                questions = set(self.train_dataset["expression"])
                self.training_labels = {r["expression"]: int(r["answer"]) for r in read_rows(kit / "train.csv")
                                        if r["expression"] in questions}
                if set(self.training_labels) != questions:
                    raise ValueError("Every selected training expression must have its supplied label")
                tok = self.processing_class
                tokens = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
                if not all(len(t) == 1 and tok.decode(t) == str(i) for i,t in enumerate(tokens)):
                    raise ValueError("Expected ten standalone digit tokens")
                self.digit_ids = torch.tensor([t[0] for t in tokens], device=self.accelerator.device)
                self.equals_ids = torch.tensor([idx for word,idx in tok.get_vocab().items() if '=' in word],
                                              device=self.accelerator.device)
                if len(self.equals_ids) == 0 or self.beta != 0 or self.loss_type != "bnpo":
                    raise ValueError("Unexpected tokenizer or GRPO objective")
                self._capture = False
                self._current_logps = None

            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                ids, used = batch["completion_ids"], batch["completion_mask"]
                texts = self.processing_class.batch_decode(ids, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)
                extra = []
                positions = digit_suffix(ids, used, self.digit_ids, self.equals_ids)
                weight_rows = []
                for i in range(0, len(inputs), 8):
                    q = inputs[i]["expression"]
                    group = texts[i:i+8]
                    if any(item["expression"] != q for item in inputs[i:i+8]):
                        raise ValueError("GRPO completions must stay grouped until reward computation")
                    if credit_positions is None:
                        extra.extend(linked_outcomes(q, group, self.training_labels[q]))
                    else:
                        delta, weights = credit_positions(q, group, self.training_labels[q], ids[i:i+8],
                                                          positions[i:i+8], self.digit_ids)
                        extra.extend(delta)
                        weight_rows.append(weights)
                deltas = batch["advantages"].new_tensor(extra)
                if weight_rows:
                    positions = torch.cat(weight_rows)
                    if not torch.allclose(positions.sum(1), 8.0 * deltas.ne(0).float()):
                        raise ValueError("Every credited draw must receive the same total weight")
                eligible = deltas.ne(0)
                audit.setdefault("suffix_outcomes", []).append(dict(
                    update=int(self.state.global_step)+1, groups=int(eligible.view(-1,8).any(1).sum()),
                    positive=int(deltas.gt(0).sum()), negative=int(deltas.lt(0).sum()),
                    positions=int((positions.ne(0) & eligible[:,None]).sum()), applied=active))
                batch["suffix_delta"] = deltas
                batch["suffix_digits"] = positions
                return batch

            def _get_per_token_logps(self, *args, **kwargs):
                logps = super()._get_per_token_logps(*args, **kwargs)
                if self._capture:
                    if self._current_logps is not None:
                        raise ValueError("Expected exactly one on-policy replay")
                    self._current_logps = logps
                return logps

            def _compute_loss(self, model, inputs):
                if not active:
                    return super()._compute_loss(model, inputs)
                if inputs["old_per_token_logps"] is not None or self.num_iterations != 1:
                    raise ValueError("Extra credit requires a single on-policy update")
                self._capture = True
                try:
                    base = super()._compute_loss(model, inputs)
                    if self._current_logps is None:
                        raise ValueError("Missing sampled-token log probabilities")
                    n = int((inputs["suffix_digits"].ne(0) & inputs["suffix_delta"].ne(0)[:,None]).sum())
                    audit["suffix_replay_positions"] = audit.get("suffix_replay_positions", 0) + n
                    return base + extra_loss(self._current_logps, inputs["suffix_delta"],
                                             inputs["suffix_digits"], inputs["completion_mask"])
                finally:
                    self._capture = False
                    self._current_logps = None
        return SuffixTrainer
    return wrap
