"""T120: T116's format collected by T116 itself, with one more sampling round, to cover every hard question.

T116 was trained on traces that T61 filled in. T61 covered 294 of the 300 `DD * DD - DD` training questions (T116 seed
43's run) and missed the same six or seven in both seeds; T116 then got most of those wrong (5 of its 9 Q25 errors on
seed 43, 6 of 12 on seed 42) and, in GRPO, they were 0/16 groups that carry no gradient. Four are the questions whose
product has 0 hundreds and needs a borrow (`32 * 95 - 53`: `3040 - 100 = 2940`, `100 - 53 = 47`, `2940 + 47 = 2987`).

T120 changes only who collects and how often. The format, the fill-in blanks, the Level-2 filter, the order of the
SFT examples and T61's traces for the five other templates are T116's (`fill_in_complement.py`); the sampling adapter
is a saved T116 run's final adapter, which already writes this format; and a last round draws 128 completions at 1.0
for each question still uncovered after T116's three rounds (T116's GRPO saw those at 1.0 in groups of 16).

The parent corpus is the T61 corpus that T116 itself was built on: the source run's record names its T61 run.
"""

import json
from pathlib import Path
import sys

import fill_in as engine
import fill_in_complement as complement
from fill_in import CORPUS_FILE, SFT_GATE  # noqa: F401  (the engine's protocol, as in fill_in_complement)

NAME = "T120"
ORDER = complement.ORDER  # T116's example order, so the corpora differ only where the collected traces do.
SHAPE_KEY = complement.SHAPE_KEY
CORPUS_TITLE = ("T120 SFT corpus (T61 traces for five templates, DD * DD - DD through the hundred filled in by T116; "
                "final answer and surface shape only)")
ROUNDS = (*engine.ROUNDS, (128, 1.0))
HARD = complement.HARD


def parent_corpus(root, source_id):
    """The T61 corpus of the T116 source run, found through that run's record."""
    record = json.loads((Path(root) / "configs" / source_id / "run.json").read_text())
    return engine.parent_corpus(root, record["source_run"])


def hard_shape(row, text):
    return complement.hard_shape(row, text)


def keep_draft(expression):
    return False


def opening(expression, text):
    return complement.opening(expression, text)


def next_prefix(expression, prefix, values):
    return complement.next_prefix(expression, prefix, values)


FORMAT = sys.modules[__name__]


def accepted(row, text):
    return engine.accepted(FORMAT, row, text)


def complement_shape(expression, text):
    """Whether a `DD * DD - DD` completion has the T116 shape. Reads no label."""
    return engine.shaped(FORMAT, expression, text)


def load_examples(train_rows, path):
    return engine.load_examples(FORMAT, train_rows, path)


def adoption(rows, traces_path):
    return engine.adoption(FORMAT, rows, traces_path)


def fill_in(model, tok, rows, temperature):
    return engine.fill_in(FORMAT, model, tok, rows, temperature)


if __name__ == "__main__":
    engine.main(FORMAT)
