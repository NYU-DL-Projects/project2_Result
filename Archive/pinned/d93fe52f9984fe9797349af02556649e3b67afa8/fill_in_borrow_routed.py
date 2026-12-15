"""T125: the last step chosen by whether the subtraction borrows, read from the product the trace itself wrote.

The user ruled on 2026-12-09 that this routing is within Level 2: splitting 78 into 70 + 8 and writing it as 100 - 22
both give the model a new operation marked true, and the routing compares only numbers already on the page.

T116's way through the hundred is wrong mostly where its last addition `X + K` carries into the hundreds when it
should not, or should and does not (T116 seed 43 and T120 lost 14 of their 19 training multiply-subtract errors after
the product; agy's count). Routing by the borrow makes both branches stay below the hundreds:

  borrow, S[-2:] < c         S - 100 = X, 100 - c = K, X + K = Y   the last two digits of X + K never reach 100
  no borrow, S[-2:] >= c     S - c = Y (T61's single subtraction)   the last two digits never borrow
(T116's 2940 + 47 = 3087 is a borrow case: in this branch a carry never happens.) The opening is T121's: T61's partial
products, or one line when the second factor ends in 0. On the 300 training questions 175 borrow and 125 do not.

Corpus. Nothing is sampled: the traces come from the saved corpora of clean runs in T122's order (T121, T120, T116
seed 43 and seed 42, then T61), each re-checked against this shape and its train.csv answer. The five other templates
keep T61's traces.

Gate. After SFT the run stops before GRPO unless SFT-only reaches SFT_GATE and each branch's validation completions
(branch read from the product the model wrote) keep that branch's shape at least BRANCH_GATE of the time: T122's SFT
had not learnt its minority branch, and GRPO then removed the other one.

Level-2 rules (Sorry-Monkey's line, with the user's ruling above): the routing compares two-character strings of
numbers on the page; the shape checks compare copies and operands only; a trace is kept by its shape and an exact
match between its final answer and the supplied train.csv label.
"""

from collections import Counter
import json
from pathlib import Path
import sys

import fill_in as engine
import fill_in_complement as complement
import fill_in_partials as partials
import fill_in_routed as routed
from clean_trace_filter import HARD, _normalize_lines
from fill_in import CORPUS_FILE  # noqa: F401  (the engine's protocol)

NAME = "T125"
ORDER = "t125-order"
SHAPE_KEY = "borrow_routed_shape"
CORPUS_TITLE = ("T125 SFT corpus (T61 traces for five templates; DD * DD - DD through the hundred when the written "
                "product's last two digits are below the subtrahend, T61's single subtraction otherwise, from saved "
                "clean corpora; final answer and surface shape only)")
ROUNDS = ()
PARENT_FALLBACK = True
SOURCE_CORPORA = routed.SOURCE_CORPORA
SFT_GATE = 296  # T124's GRPO added nothing to its SFT, so the SFT must start near the line's best (Codex, node 4).
BRANCH_GATE = 0.85  # Each branch's validation completions in its shape; read by group_workflow.branch_gate_problem.
MAX_NO_PRODUCT = 2  # Validation multiply-subtract completions with no readable product.
parent_corpus = engine.lineage_parent_corpus


def borrows(expression, product):
    """Whether the last subtraction borrows: the written product's last two digits, as text, below the subtrahend's.

    A product shorter than two digits is never a borrow; the shape check then rejects the trace anyway."""
    return len(product) >= 2 and product[-2:] < HARD.fullmatch(expression)[3]


def hard_shape(row, text):
    """T125 shape of a `DD * DD - DD` trace ending in the supplied answer."""
    product = routed.written_product(row["expression"], text)
    if product is None:
        return False
    if not borrows(row["expression"], product):
        return partials.hard_shape(row, text)
    one_line = len(_normalize_lines(text)) == 5  # T116's lines after a one-line product.
    return complement.hard_shape(row, text) and one_line == partials.one_line(row["expression"])


def keep_draft(expression):
    return True


def opening(expression, text):
    return None


def next_prefix(expression, prefix, values):
    return None


FORMAT = sys.modules[__name__]


def accepted(row, text):
    return engine.accepted(FORMAT, row, text)


def borrow_routed_shape(expression, text):
    """Whether a `DD * DD - DD` completion has the T125 shape. Reads no label."""
    return engine.shaped(FORMAT, expression, text)


def load_examples(train_rows, path):
    return engine.load_examples(FORMAT, train_rows, path)


def adoption(rows, traces_path):
    """The engine's count, plus each branch's: completions whose written product borrows or not, and how many of
    them have the shape. Reads no label."""
    report = engine.adoption(FORMAT, rows, traces_path)
    expressions = {row["id"]: row["expression"] for row in rows}
    questions, in_shape = Counter(), Counter()
    for line in Path(traces_path).read_text().splitlines():
        item = json.loads(line)
        expression = expressions[item["id"]]
        if not HARD.fullmatch(expression):
            continue
        product = routed.written_product(expression, item["completion"])
        branch = "no_product" if product is None else "borrow" if borrows(expression, product) else "no_borrow"
        questions.update([branch])
        in_shape.update([branch] if engine.shaped(FORMAT, expression, item["completion"]) else [])
    report["DD * DD - DD"]["branches"] = {k: {"questions": questions[k], "in_shape": in_shape[k]}
                                          for k in ("borrow", "no_borrow", "no_product")}
    return report


def fill_in(model, tok, rows, temperature):
    return engine.fill_in(FORMAT, model, tok, rows, temperature)


if __name__ == "__main__":
    engine.main(FORMAT)
