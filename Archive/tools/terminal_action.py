"""Assign action credit at a self-written correct final line on one-operation prompts."""
import re
from functools import partial

from group_recipes import TEMPLATES, template_of
from reward import parse_answer

FINAL_LINE = re.compile(r"^[ \t]*FINAL:[ \t]*[+-]?[0-9]{1,6}[ \t]*\r?$", re.I | re.M)


def first_correct_final(text, gold):
    line = FINAL_LINE.search(text)
    if line and parse_answer(text[:line.end()]) == gold:
        return line


def terminal_action(text, ids, gold, end_ids, decode):
    line = first_correct_final(text, gold)
    if line is None or not ids:
        return 0., []
    tail = text[line.end():]
    if not tail.strip():
        if ids[-1] in end_ids and parse_answer(text) == gold:
            return 0.25, [len(ids)-1]
        return 0., []
    # A blank line alone is harmless. Mark the first actual content the model adds.
    offset = line.end() + len(tail) - len(tail.lstrip())
    if parse_answer(text) == gold:
        return 0., []
    for i in range(len(ids)):
        part = decode(ids[:i+1])
        if len(part)>offset:
            if part[:offset+1] != text[:offset+1]:
                raise ValueError("Final-line spill does not align with its sampled token")
            return -0.75,[i]
    raise ValueError("Could not locate the emitted content after the final answer")


def group_actions(expression, texts, seqs, gold, end_ids, decode):
    if len(texts)!=8 or len(seqs)!=8:
        raise ValueError("Expected one group of eight fresh completions")
    if template_of(expression) not in TEMPLATES[:3]:
        return [0.]*8,[[] for _ in texts]
    events=[terminal_action(t,ids,gold,end_ids,decode) for t,ids in zip(texts,seqs,strict=True)]
    return [v for v,_ in events],[p for _,p in events]


def trainer_actions(trainer, expression, texts, seqs, gold):
    model=trainer.accelerator.unwrap_model(trainer.model)
    ends=model.generation_config.eos_token_id
    end_ids={ends} if isinstance(ends,int) else set(ends)
    decode=partial(trainer.processing_class.decode,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return group_actions(expression,texts,seqs,gold,end_ids,decode)
