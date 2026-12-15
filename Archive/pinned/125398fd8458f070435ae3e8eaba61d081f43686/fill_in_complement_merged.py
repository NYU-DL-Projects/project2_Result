"""T123: T116's lines from the union of the T116-format corpora, the corpus control for T122.

T116 seed 43's corpus (filled in by T61) and T120's (filled in by T116 seed 43) each cover 294 of the 300
`DD * DD - DD` training questions, a different six missing; together they cover 298. T123 trains T116's recipe on
that union and changes nothing else, so that T122 can be read against it: a gain of T122 over T123 comes from writing
the last step by the product's hundreds digit, not from the extra questions both corpora share.

Corpus. Nothing is sampled: T120's traces first, then T116 seed 43's and T116 seed 42's, each re-checked against
T116's shape and its train.csv answer (`SOURCE_CORPORA` in `fill_in.py`). Example order is T116's. The five other
templates keep T61's traces. Level-2 rules are T116's (`fill_in_complement.py`).
"""

import sys

import fill_in as engine
import fill_in_complement as complement
import fill_in_routed as routed
from fill_in import CORPUS_FILE, SFT_GATE  # noqa: F401  (the engine's protocol)

NAME = "T123"
ORDER = complement.ORDER
SHAPE_KEY = complement.SHAPE_KEY
CORPUS_TITLE = ("T123 SFT corpus (T61 traces for five templates; DD * DD - DD through the hundred from the union of "
                "the T120 and T116 corpora; final answer and surface shape only)")
ROUNDS = ()
SOURCE_CORPORA = (routed.T120_RUN, routed.T116_S43_RUN, routed.T116_S42_RUN)
parent_corpus = engine.lineage_parent_corpus


def hard_shape(row, text):
    return complement.hard_shape(row, text)


def keep_draft(expression):
    return True


def opening(expression, text):
    return None


def next_prefix(expression, prefix, values):
    return None


FORMAT = sys.modules[__name__]


def accepted(row, text):
    return engine.accepted(FORMAT, row, text)


def complement_shape(expression, text):
    return engine.shaped(FORMAT, expression, text)


def load_examples(train_rows, path):
    return engine.load_examples(FORMAT, train_rows, path)


def adoption(rows, traces_path):
    return engine.adoption(FORMAT, rows, traces_path)


def fill_in(model, tok, rows, temperature):
    return engine.fill_in(FORMAT, model, tok, rows, temperature)


if __name__ == "__main__":
    engine.main(FORMAT)
