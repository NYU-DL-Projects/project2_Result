"""Assign terminal-outcome contrast to competing actions in short arithmetic traces."""
from itertools import product

from group_recipes import TEMPLATES, template_of
from reward import parse_answer
from soft_gate_pilot import equation_steps
from stop_after_work import stop_pattern


def correct_example(question, text, gold):
    shape = template_of(question)
    if parse_answer(text) != gold or shape == TEMPLATES[-1]:
        return False
    if shape in TEMPLATES[:3]:
        return stop_pattern(question, text) == "stopped"
    return 1 <= equation_steps(text.strip().splitlines()[:-1]) <= 4


def outcome_branches(question, texts, ids, gold):
    """First competing sampled token of each eligible success/error pair at a shared prefix."""
    if len(texts) != 8 or len(ids) != 8:
        raise ValueError("Expected eight draws from one training expression")
    good = [i for i,t in enumerate(texts) if correct_example(question,t,gold)]
    wrong = [i for i,t in enumerate(texts) if parse_answer(t) != gold]
    positions = [set() for _ in texts]
    for i,j in product(good,wrong):
        for k,(left,right) in enumerate(zip(ids[i],ids[j])):
            if left != right:
                positions[i].add(k)
                positions[j].add(k)
                break
    active = [i for i,selected in enumerate(positions) if selected]
    center = sum(i in good for i in active) / len(active) if active else 0.
    deltas = [2. * (int(i in good) - center) if selected else 0.
              for i,selected in enumerate(positions)]
    return deltas, [sorted(s) for s in positions]


def anchor_trainer(factory, audit, *, apply, actions=None):
    import torch

    def build(parent):
        class AnchorTrainer(factory(parent)):
            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                ids, mask = batch["completion_ids"], batch["completion_mask"].bool()
                evidence = []
                for start in range(0,len(ids),8):
                    q = inputs[start]["expression"]
                    if template_of(q) == TEMPLATES[-1]:
                        continue
                    block = slice(start,start+8)
                    seq = [row[used].tolist() for row,used in zip(ids[block],mask[block],strict=True)]
                    texts = self.processing_class.batch_decode(seq, skip_special_tokens=True,
                                                               clean_up_tokenization_spaces=False)
                    if actions is None:
                        delta, slots = outcome_branches(q,texts,seq,self.training_labels[q])
                    else:
                        delta, slots = actions(self,q,texts,seq,self.training_labels[q])
                    if not any(delta):
                        continue
                    if batch["suffix_delta"][block].any() or batch["suffix_digits"][block].any():
                        raise ValueError("Unexpected existing hard-split credit on a non-hard question")
                    evidence.append(dict(expression=q, sampled_ids=seq, delta=delta, positions=slots))
                    if apply:
                        batch["suffix_delta"][block] = batch["suffix_delta"].new_tensor(delta)
                        for j,cols in enumerate(slots,start):
                            if cols:
                                pos = torch.nonzero(mask[j]).flatten()[cols]
                                batch["suffix_digits"][j,pos] = 8. / len(cols)
                audit.setdefault("anchor_branch_updates",[]).append(dict(
                    update=int(self.state.global_step)+1, applied=apply, groups=evidence))
                return batch
        return AnchorTrainer
    return build
