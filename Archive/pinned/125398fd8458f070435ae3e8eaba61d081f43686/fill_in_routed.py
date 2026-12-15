"""T122: the last step chosen by the hundreds digit of the product the trace itself wrote.

T116's way through the hundred (`S - 100`, `100 - c`, `X + K`) is right on almost every multiply-subtract question but
weak where the product has 0 hundreds and the subtraction borrows (`3040 - 100 = 2940`, then `2940 + 47` written as
3087): on those 22 training questions T116 seed 43 scored 17, T120 19, while T61's single subtraction (T115 seed 43)
scored 22. Over the 34 training questions whose product has 0 hundreds, T115 seed 43 scored 34, T116 seed 43 29 and
T120 31; over the other 266, 262, 262 and 259. T122 writes the last step by the hundreds digit of the product written
on the line before it:

  32 * 95 - 53: written product 3040,        42 * 95 - 35: written product 3990,
  hundreds digit 0, T121's lines              other digit, T116's lines
  32 * 90 = 2880                              42 * 90 = 3780
  32 * 5 = 160                                42 * 5 = 210
  2880 + 160 = 3040                           3780 + 210 = 3990
  3040 - 53 = 2987                            3990 - 100 = 3890
  FINAL: 2987                                 100 - 35 = 65
                                              3890 + 65 = 3955
                                              FINAL: 3955
The opening is T121's: T61's partial products, or one line when the second factor ends in 0.

Corpus. Nothing is sampled: the traces come from the saved corpora of clean runs, read in a fixed order, each
re-checked against this shape and its train.csv answer (`SOURCE_CORPORA` in `fill_in.py`): T121 (T61's lines,
collected by T115 seed 43), T120 (T116's lines, collected by T116 seed 43), T116 seed 43 and T116 seed 42 (T116's
lines, collected by T61), then T61's own trace when it has the shape (`PARENT_FALLBACK`). The five other templates
keep T61's traces.

Level-2 rules (Sorry-Monkey's line): the choice reads one character of a number the trace itself wrote; the shape
checks compare copies and operands only; a trace is kept by its shape and an exact match between its final answer
and the supplied train.csv label. Every trace was written by a clean adapter. No intermediate value is computed here,
which Archive/test/test_t122_routed.py checks.
"""

import sys

import fill_in as engine
import fill_in_complement as complement
import fill_in_partials as partials
from clean_trace_filter import HARD, _normalize_lines
from fill_in import CORPUS_FILE, SFT_GATE, SUM_LINE, direct_product  # noqa: F401  (the engine's protocol)

NAME = "T122"
ORDER = "t122-order"
SHAPE_KEY = "routed_shape"
CORPUS_TITLE = ("T122 SFT corpus (T61 traces for five templates; DD * DD - DD with T61's single subtraction when the "
                "written product has 0 hundreds and T116's lines otherwise, from saved clean corpora; final answer "
                "and surface shape only)")
ROUNDS = ()  # Nothing is sampled; the saved corpora cover the questions.
PARENT_FALLBACK = True
T121_RUN = "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"
T120_RUN = "12-09-00-52_C_sft-grpo-T120-fromT116-self-collected"
T116_S43_RUN = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43"
T116_S42_RUN = "12-07-20-23_C_sft-grpo-T116-fromT61-hundred-complement"
SOURCE_CORPORA = (T121_RUN, T120_RUN, T116_S43_RUN, T116_S42_RUN)
parent_corpus = engine.lineage_parent_corpus


def written_product(expression, text):
    """The product as the trace writes it, or None: its one line (second factor ends in 0) or the partial sum."""
    lines = _normalize_lines(text)
    if not lines:
        return None
    if partials.one_line(expression):
        return direct_product(expression, lines[0])
    total = SUM_LINE.fullmatch(lines[2]) if len(lines) >= 3 else None
    return total[3] if total else None


def zero_hundreds(product):
    """Whether the written product's hundreds digit is 0, read as a character."""
    return len(product) >= 3 and product[-3] == "0"


def hard_shape(row, text):
    """T122 shape of a `DD * DD - DD` trace ending in the supplied answer."""
    product = written_product(row["expression"], text)
    if product is None:
        return False
    if zero_hundreds(product):
        return partials.hard_shape(row, text)
    one_line = len(_normalize_lines(text)) == 5  # T116's lines after a one-line product.
    return complement.hard_shape(row, text) and one_line == partials.one_line(row["expression"])


def keep_draft(expression):
    return True  # Only used if rounds are added: a reply is kept whole when it has the shape.


def opening(expression, text):
    return None


def next_prefix(expression, prefix, values):
    return None


FORMAT = sys.modules[__name__]


def accepted(row, text):
    return engine.accepted(FORMAT, row, text)


def routed_shape(expression, text):
    """Whether a `DD * DD - DD` completion has the T122 shape. Reads no label."""
    return engine.shaped(FORMAT, expression, text)


def load_examples(train_rows, path):
    return engine.load_examples(FORMAT, train_rows, path)


def adoption(rows, traces_path):
    return engine.adoption(FORMAT, rows, traces_path)


def fill_in(model, tok, rows, temperature):
    return engine.fill_in(FORMAT, model, tok, rows, temperature)


if __name__ == "__main__":
    engine.main(FORMAT)
