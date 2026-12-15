"""T118: T117's two-digit chunks with a fixed set of lines, so the model never decides whether a line is written.

T117 seed 42 with three SFT epochs (`12-08-03-55_C_sft-grpo-T117-fromT61-sft3`) wrote the T117 shape on 33/50
validation multiply-subtract questions and was right on 31 of them, but 7 of its 15 out-of-shape errors added a carry
that is not there (`20 + 28 = 48`, then `46 + 5 + 1`): in T117 the carry term, the addition above the last two digits
and the carry back appear only when the numbers call for them. T118 always writes them. A number below 100 has 0 above
its last two digits, so a carry that does not happen is written `+ 0`, read from the model's own sum as the carry 1 is.

  DD * DD - DD    66 * 70 = 4620
                  66 * 8 = 528
                  20 + 28 = 48           last two digits of the partial products
                  46 + 5 + 0 = 51        the digits above them, plus the carry: 0, because 48 has no hundreds digit
                  51 - 1 = 50            borrow 100
                  100 - 26 = 74
                  48 + 74 = 122
                  50 + 1 = 51            carry back: the hundreds digit of 122 (+ 0 when the sum is below 100)
                  5100 + 22 = 5122       reassemble
                  FINAL: 5122
When a factor ends in 0, T61's one-line product replaces the two partial products and their sum, as in T117. When the
hundreds are 0 after the carry back, the last two digits are the answer and no reassembly line is written, as in T117.

Collection, filtering and the Level-2 rules are T117's (`fill_in_chunks.py`): every computed number is written by T61;
inserted text is the subtrahend, copies of T61's numbers whole or cut by place value (now including the 0 above the
last two digits of a number below 100), and the constants 1, 100 and 00.
"""

import sys

import fill_in as engine
import fill_in_chunks as chunks
from fill_in import CORPUS_FILE, SFT_GATE, parent_corpus  # noqa: F401  (the engine's protocol, as in fill_in_chunks)

NAME = "T118"
ORDER = "t118-order"
SHAPE_KEY = "fixed_chunk_shape"
CORPUS_TITLE = ("T118 SFT corpus (T61 traces for five templates, fill-in traces for DD * DD - DD in two-digit chunks "
                "with a fixed set of lines; final answer and surface shape only)")
STRICT_BLANKS = chunks.STRICT_BLANKS
MAX_BLANKS = chunks.MAX_BLANKS
MAX_TARGET_TOKENS = chunks.MAX_TARGET_TOKENS
HARD = chunks.HARD


def hard_shape(row, text):
    """T118 shape of a `DD * DD - DD` trace ending in the supplied answer. Checks copies, cuts and written forms only."""
    return chunks.hard_shape(row, text, fixed=True)


def keep_draft(expression):
    return False


def opening(expression, text):
    return chunks.opening(expression, text, fixed=True)


def next_prefix(expression, prefix, values):
    return chunks.next_prefix(expression, prefix, values, fixed=True)


FORMAT = sys.modules[__name__]


def accepted(row, text):
    return engine.accepted(FORMAT, row, text)


def fixed_chunk_shape(expression, text):
    """Whether a `DD * DD - DD` completion has the T118 shape. Reads no label."""
    return engine.shaped(FORMAT, expression, text)


def load_examples(train_rows, path):
    return engine.load_examples(FORMAT, train_rows, path)


def adoption(rows, traces_path):
    return engine.adoption(FORMAT, rows, traces_path)


def fill_in(model, tok, rows, temperature):
    return engine.fill_in(FORMAT, model, tok, rows, temperature)


if __name__ == "__main__":
    engine.main(FORMAT)
