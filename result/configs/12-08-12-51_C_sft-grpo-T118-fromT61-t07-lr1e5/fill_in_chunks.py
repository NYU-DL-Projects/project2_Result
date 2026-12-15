"""T117: every addition and subtraction above two digits written in two-digit chunks, carries and borrows on their own lines.

The rule is the same for every template: an addition or subtraction whose operands exceed two digits is done on
the last two digits and on the digits above them separately, and a carry or borrow between the two is a line of its
own. Two-digit additions and subtractions, one-digit products and two-digit-by-one-digit products stay as they are:
per written line they were already wrong far less often (T65's rollouts: 0.01-0.7%) than four-digit additions and
subtractions (2-14%). In the course templates only `DD * DD - DD` contains such a step, so only its traces change;
the other five keep T61's traces. A subtraction goes through the hundred, as in T116, so it never meets a negative
two-digit difference.

  DD * DD - DD    57 * 70 = 3990
                  57 * 9 = 513
                  90 + 13 = 103          last two digits of the partial products; 103 shows the carry
                  39 + 5 + 1 = 45        the digits above them, plus that carry: the sum is 4503
                  45 - 1 = 44            borrow 100
                  100 - 22 = 78
                  3 + 78 = 81            last two digits of the sum plus 100 - c; no carry back
                  4400 + 81 = 4481       reassemble
                  FINAL: 4481
Lines that change only with the numbers:
- A carry into the hundreds joins the addition of the digits above the last two (`39 + 5 + 1`); when there is only
  one term there (a ones product below 100 and no carry), that line is not written.
- A carry back after the complement is a line of its own (`44 + 1 = 45`).
- The answer is reassembled from the hundreds and the last two digits; when the hundreds are still 0 after the carry
  back, the last two digits are the answer and no reassembly line is written.
- When a factor ends in 0, T61's one-line product replaces the two partial products and the sum of their chunks.

Collection (fill-in, `fill_in.py`). T61 answers the unchanged training prompt; its partial-product lines (or its
one-line product) are kept, and its reply is continued one blank at a time. Inserted text is limited to:
- copies of numbers T61 wrote earlier in the same reply, whole or cut by place value (3990 -> 39 and 90; the 1 in
  103 is its hundreds digit, read from the model's own number, never computed);
- the subtrahend c from the question, and the constants 1 and 100 of the format (`- 1`, `100 - c`, the `00` that
  places a number in the hundreds).
Every computed number is written by T61. Each blank only accepts the written form of its slot (no leading zeros,
a bounded number of ASCII digits, a low-chunk sum below 200, a one- or two-digit complement), and the reassembled answer
must repeat the hundreds and the last two digits written above it. These are checks of the written form only; a
wrong value with consistent copies, or two errors that cancel, still reaches the final-answer filter, as in T65.

Level-2 rules (Sorry-Monkey's line): traces are kept by surface shape and an exact match between the final answer and
the supplied train.csv label. No intermediate value is computed here: digits are cut, joined and compared as text,
the module has no multiplication, subtraction, power, floor division or modulo operator and calls no numeric builtin
(`int` only reads the final label), which Archive/test/test_t117_fill_in_chunks.py checks.
"""

import re
import sys

import fill_in as engine
from clean_trace_filter import HARD, _normalize_lines, surface_partial_products
from fill_in import CORPUS_FILE, SFT_GATE, direct_product, parent_corpus

NAME = "T117"
ORDER = "t117-order"
SHAPE_KEY = "chunk_shape"
CORPUS_TITLE = ("T117 SFT corpus (T61 traces for five templates, fill-in traces for DD * DD - DD in two-digit "
                "chunks; final answer and surface shape only)")
STRICT_BLANKS = True  # A value must end at a line break; an unfinished 8-token run is not a value.
MAX_BLANKS = 8  # The longest form has eight blanks, the final answer included.
MAX_TARGET_TOKENS = 128  # The greedy decoding budget at inference.

# The written form each blank accepts, in ASCII digits only. A low-chunk sum is one or two digits, or three starting
# with 1; the complement of a two-digit subtrahend from 100 has one or two digits and no leading zero.
SLOTS = {
    "low": re.compile(r"[1-9]?[0-9]|1[0-9][0-9]"),
    "high": re.compile(r"[1-9][0-9]?"),
    "borrowed": re.compile(r"0|[1-9][0-9]?"),
    "complement": re.compile(r"[1-9][0-9]?"),
    "answer": re.compile(r"[1-9][0-9]{0,3}"),
}
# Two-digit factors: a product by a multiple of ten, or a one-line product, has three or four digits; a product by a
# single digit has at most three.
PRODUCT_LINE = re.compile(r"([1-9][0-9]?) \* ([1-9][0-9]?) = ([1-9][0-9]{0,3})")
WIDE_PRODUCT = re.compile(r"[1-9][0-9]{2,3}")
NARROW_PRODUCT = re.compile(r"[1-9][0-9]{0,2}")


class _Need(Exception):
    """The walk reached a blank that has no value yet; `head` is the text written before it."""

    def __init__(self, head):
        super().__init__(head)
        self.head = head


class _Invalid(Exception):
    """A written number does not have the form its place in the format requires."""


def _high(number):
    """The digits above the last two, as text ('' for a number below 100)."""
    return number[:-2]


def _low(number):
    """The last two digits as a number written without leading zeros ('03' -> '3', '00' -> '0')."""
    return number[-2:].lstrip("0") or "0"


def _walk(expression, products, values, fixed=False):
    """Follow the format with the filled `values` in order.

    Raises `_Need(head)` at the first blank without a value and `_Invalid` when a value, or a number the format would
    insert, lacks the form its place requires. Returns (reassembled answer, final answer) once every blank is filled.
    With `fixed` (T118) the addition above the last two digits and the carry back are always written: a number below
    100 has 0 above its last two digits, so a carry that does not happen is written as `+ 0`.
    """
    c = HARD.fullmatch(expression)[3]
    filled = iter(values)

    def fill(head, slot):
        for value in filled:
            if not SLOTS[slot].fullmatch(value):
                raise _Invalid(head)
            return value
        raise _Need(head)

    if len(products) == 2:
        first, second = products
        low_sum = fill(f"{_low(first)} + {_low(second)} = ", "low")
        if fixed:
            high = fill(" + ".join(_high(n) or "0" for n in (first, second, low_sum)) + " = ", "high")
        else:
            terms = [part for part in (_high(first), _high(second), _high(low_sum)) if part]
            high = fill(" + ".join(terms) + " = ", "high") if len(terms) > 1 else "".join(terms)
        low = _low(low_sum)
    else:
        (product,) = products
        high, low = _high(product), _low(product)
    if not SLOTS["high"].fullmatch(high):  # A product of two-digit factors has hundreds; nothing is made up.
        raise _Invalid(high)
    high = fill(f"{high} - 1 = ", "borrowed")
    complement = fill(f"100 - {c} = ", "complement")
    low_sum = fill(f"{low} + {complement} = ", "low")
    if fixed:  # After a carry back the hundreds are at least 1, as in T117; after + 0 they may stay 0.
        high = fill(f"{high} + {_high(low_sum) or '0'} = ", "high" if _high(low_sum) else "borrowed")
    elif _high(low_sum):
        high = fill(f"{high} + {_high(low_sum)} = ", "high")
    if high == "0":
        answer = _low(low_sum)
    else:
        answer = fill(f"{high}00 + {_low(low_sum)} = ", "answer")
        if _high(answer) != high or _low(answer) != _low(low_sum):  # The reassembly repeats both chunks as written.
            raise _Invalid(answer)
    return answer, fill("FINAL: ", "answer")


def _products(expression, lines):
    """The kept opening and its product results, or (None, None). Collection and filtering both pass normalized lines.

    Either the one-line product when a factor ends in 0, or two surface-split partial products. Only the kept lines
    are read; a product by a multiple of ten must have hundreds, as every one of two-digit factors does.
    """
    if lines and PRODUCT_LINE.fullmatch(lines[0]) and direct_product(expression, lines[0]) is not None:
        kept = lines[:1]
    elif len(lines) >= 2 and all(PRODUCT_LINE.fullmatch(line) for line in lines[:2]):
        kept = lines[:2] if surface_partial_products(expression, lines[:2]) is not None else None
    else:
        kept = None
    if kept is None:
        return None, None
    matches = [PRODUCT_LINE.fullmatch(line) for line in kept]
    # The product by the tens of the split factor has two two-digit operands; the product by its ones digit has a
    # one-digit operand. A one-line product has two two-digit factors.
    wide = [len(m[1]) == 2 and len(m[2]) == 2 for m in matches]
    if (len(matches) == 2 and sorted(wide) != [False, True]) or not all(
            (WIDE_PRODUCT if is_wide else NARROW_PRODUCT).fullmatch(m[3]) for m, is_wide in zip(matches, wide)):
        return None, None
    return kept, [m[3] for m in matches]


def hard_shape(row, text, fixed=False):
    """T117 (or, with `fixed`, T118) shape of a `DD * DD - DD` trace ending in the supplied answer. Checks copies, cuts
    and written forms only."""
    expression = row["expression"]
    if not HARD.fullmatch(expression):
        return False
    lines = _normalize_lines(text)
    kept, products = _products(expression, lines)
    if kept is None:
        return False
    values = []
    try:
        for line in lines[len(kept):]:
            try:
                _walk(expression, products, values, fixed)
                return False  # A line after the final answer.
            except _Need as need:
                if not line.startswith(need.head):
                    return False
                values.append(line[len(need.head):])
        answer, final = _walk(expression, products, values, fixed)
    except (_Need, _Invalid):
        return False
    return final == answer and final == str(int(row["answer"]))


def keep_draft(expression):
    return False


def opening(expression, text, fixed=False):
    """T61's kept product lines and the first inserted head, or None. Lines are recognized as `hard_shape` reads them."""
    if not HARD.fullmatch(expression):
        return None
    kept, products = _products(expression, _normalize_lines(text))
    if kept is None:
        return None
    try:
        _walk(expression, products, [], fixed)
    except _Need as need:
        return "\n".join(kept) + "\n" + need.head
    except _Invalid:
        return None


def next_prefix(expression, prefix, values, fixed=False):
    """The prefix with the newest value and the next head (`FINAL: ` before the last), or None if the value breaks
    the format."""
    if not HARD.fullmatch(expression):
        return None
    _, products = _products(expression, prefix.split("\n"))
    if products is None:
        return None
    try:
        _walk(expression, products, values, fixed)
    except _Need as need:
        return prefix + values[-1] + "\n" + need.head
    except _Invalid:
        return None
    return None  # No blank is left after the final answer.


FORMAT = sys.modules[__name__]


def accepted(row, text):
    return engine.accepted(FORMAT, row, text)


def chunk_shape(expression, text):
    """Whether a `DD * DD - DD` completion has the T117 shape. Reads no label."""
    return engine.shaped(FORMAT, expression, text)


def load_examples(train_rows, path):
    return engine.load_examples(FORMAT, train_rows, path)


def adoption(rows, traces_path):
    return engine.adoption(FORMAT, rows, traces_path)


def fill_in(model, tok, rows, temperature):
    return engine.fill_in(FORMAT, model, tok, rows, temperature)


if __name__ == "__main__":
    engine.main(FORMAT)
