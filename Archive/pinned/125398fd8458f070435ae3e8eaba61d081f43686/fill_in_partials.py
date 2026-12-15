"""T121: T61 2.0. T61's own format, recollected by T115 seed 43, with the one-line product T61 itself writes.

T61's corpus covered 277 of the 300 `DD * DD - DD` training questions. Its filter accepted only the four-equation
partial-product trace, which splits the second factor into tens and ones. When the second factor ends in 0 that split
has nothing to add, and T61 and T115 write the product in one line instead (`31 * 60 = 1860`; T115 seed 43 greedy:
26 of the 26 such training questions, all correct; when only the first factor ends in 0 they split the second factor
as usual, 27 of 27). 19 of the 23 missing questions are of this kind, dropped for their shape. T121 keeps T61's
format and takes the shape from the second factor:

  42 * 95 - 35 (T61's four equations)        31 * 60 - 33 (second factor ends in 0)
  42 * 90 = 3780                              31 * 60 = 1860
  42 * 5 = 210                                1860 - 33 = 1827
  3780 + 210 = 3990                           FINAL: 1827
  3990 - 35 = 3955
  FINAL: 3955

Collection (`fill_in.py`). T115 seed 43 `step-0100` (the cleanest adapter on these questions: 296/300 greedy on the
training multiply-subtract questions) answers the unchanged training prompt.
  - The second factor does not end in 0: its whole reply is kept when it is T61's four-equation trace ending in the
    label.
  - The second factor ends in 0: the reply is written one blank at a time:
    `{a} * {b} = ___`, `{P} - {c} = ___`, `FINAL: ___`, where a, b and c are the input operands and P is the
    model's own product copied as text.
One greedy draw, 8 at 0.7, 16 at 1.0 and 128 at 1.0 for questions still uncovered (as T120). A question no round
covers keeps its T61 trace when that trace has the shape (PARENT_FALLBACK), so the corpus is the union of the two
collectors. The five other templates keep T61's traces.

Level-2 rules (Sorry-Monkey's line): inserted text is the input operands, copies of the model's numbers and the
format's text, never a value computed from them. A completion is kept only by its surface shape and an exact match
between its final answer and the supplied train.csv label. This module computes no intermediate value, which
Archive/test/test_t121_partials.py checks.
"""

import sys

import fill_in as engine
from clean_trace_filter import HARD, _normalize_lines, format_only_partial_products
from fill_in import CORPUS_FILE, DIGITS, SFT_GATE, direct_product  # noqa: F401  (the engine's protocol)

NAME = "T121"
ORDER = "t121-order"
SHAPE_KEY = "partials_shape"
CORPUS_TITLE = ("T121 SFT corpus (T61 traces for five templates; DD * DD - DD in T61's partial products, or one line "
                "when the second factor ends in 0, collected by T115 with T61's traces where it has none; final "
                "answer and surface shape only)")
ROUNDS = (*engine.ROUNDS, (128, 1.0))
PARENT_FALLBACK = True
parent_corpus = engine.lineage_parent_corpus


def one_line(expression):
    """Whether the second factor of `DD * DD - DD` ends in 0, read from its digits (False for other templates)."""
    match = HARD.fullmatch(expression)
    return bool(match) and match[2].endswith("0")


def _filled(line, head):
    """The number after a fixed head, or None."""
    rest = line[len(head):] if line.startswith(head) else ""
    return rest if DIGITS.fullmatch(rest) else None


def hard_shape(row, text):
    """T121 shape of a `DD * DD - DD` trace ending in the supplied answer. Compares copies and operands only."""
    expression, label = row["expression"], row["answer"]
    if not one_line(expression):
        return format_only_partial_products(row, text)
    c = HARD.fullmatch(expression)[3]
    lines = _normalize_lines(text)
    if len(lines) != 3:
        return False
    product = direct_product(expression, lines[0])
    result = _filled(lines[1], f"{product} - {c} = ") if product is not None else None
    return result is not None and lines[2] == f"FINAL: {result}" and result == str(int(label))


def keep_draft(expression):
    return not one_line(expression)


def opening(expression, text):
    """The one-line product head: the two input operands as the question writes them."""
    a, b, _ = HARD.fullmatch(expression).groups()
    return f"{a} * {b} = "


def next_prefix(expression, prefix, values):
    c = HARD.fullmatch(expression)[3]
    if len(values) == 1:
        return prefix + f"{values[0]}\n{values[0]} - {c} = "
    return prefix + f"{values[1]}\nFINAL: "


FORMAT = sys.modules[__name__]


def accepted(row, text):
    return engine.accepted(FORMAT, row, text)


def partials_shape(expression, text):
    """Whether a `DD * DD - DD` completion has the T121 shape. Reads no label."""
    return engine.shaped(FORMAT, expression, text)


def load_examples(train_rows, path):
    return engine.load_examples(FORMAT, train_rows, path)


def adoption(rows, traces_path):
    return engine.adoption(FORMAT, rows, traces_path)


def fill_in(model, tok, rows, temperature):
    return engine.fill_in(FORMAT, model, tok, rows, temperature)


if __name__ == "__main__":
    engine.main(FORMAT)
