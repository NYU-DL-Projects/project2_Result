"""Script-written worked solutions for the training questions, and the GRPO reward that reads them (T131 to T134).

Course staff ruled on 2026-12-11 (course Slack) that a small script may write a worked solution for each training
question, kept only when its final answer matches the train.csv label, for SFT, and that these solutions may also be
used in the GRPO reward, provided nothing leaks from the test set. This module writes one solution per question from
its expression alone; the workflow passes it only the 1,800 train.csv rows, checks every final answer against the
label with the course parser, and writes no new question. Validation questions reach it only to score the shape of the
model's own validation completions, never as training targets.

Every product of a number of two digits or more by a one-digit or a whole-tens factor is split by the multiplicand's
tens and ones on one line, `78 * 7 = 490 + 56 = 546`, and is written in one step when the multiplicand is below 10 or
ends in 0. A `DD * DD - DD` trace writes the tens partial product, the ones partial product (absent when the second
factor ends in 0) and their sum. FORMATS then decide its last step:
  borrow-hundred   (T131) borrow a hundred from the product, subtract from the low part, add back the round hundreds:
                   `7566 = 7400 + 166`, `166 - 68 = 98`, `7400 + 98 = 7498`. The last addition never carries out of
                   the tens, and the shape never depends on whether the subtraction borrows.
  single-subtract  (T132) one subtraction, `7566 - 68 = 7498`, as T61 and T121 write it.
  carry-free       (T134, node 10) the sum of the partial products adds the second one's leading place first, then
                   the rest (`3990 + 513 = 4490 + 13 = 4503`, `1260 + 42 = 1300 + 2 = 1302`), and the hundred is
                   borrowed only when the product's last two digits are below the subtrahend (`7566 = 7400 + 166` for
                   68; `7586 = 7500 + 86` for 68), so the last addition only fills in the last two digits.
                   borrow-hundred borrows always: for 125 of the 300 training questions that leaves a last addition
                   that carries into the hundreds (`1900 + 145`). Both branches have the same shape, so `in_shape`
                   also checks the branch the completion took against the product it wrote.

`78 * 97 - 68` in borrow-hundred:
    78 * 90 = 6300 + 720 = 7020
    78 * 7 = 490 + 56 = 546
    7020 + 546 = 7566
    7566 = 7400 + 166
    166 - 68 = 98
    7400 + 98 = 7498
    FINAL: 7498
The other templates: `47 + 38 = 85`; `83 - 56 = 27`; `88 * 8 = 640 + 64 = 704`; `5 * 5 = 25` then `19 + 25 = 44`;
`52 - 25 = 27` then `27 * 7 = 140 + 49 = 189`.
"""

import re

FORMATS = ("borrow-hundred", "single-subtract", "carry-free")
MAX_TARGET_TOKENS = 122  # Longest target, end-of-turn token included; the course decoder allows 128 new tokens.
SFT_GATE = 294  # Minimum SFT-only validation score before GRPO starts.
SHAPE_GATE = 45  # Minimum validation multiply-subtract completions (of 50) in the format's shape after SFT.
BRANCH_GATE = 0.85  # carry-free: minimum share of each branch (borrow, no borrow) in shape after SFT, as T125's gate.
HARD_TEMPLATE = "DD * DD - DD"
EXACT_REWARD = 1.0  # Correct final answer and every working line equal to the script's.
CORRECT_BASE, CORRECT_PREFIX = 0.5, 0.3  # Correct final answer, other working: 0.5 + 0.3 * matched prefix share.
WRONG_PREFIX = 0.35  # Parsed wrong final answer: 0.35 * matched prefix share. An unparsed completion earns 0.

_PATTERNS = {
    "DD + DD": re.compile(r"(\d+) \+ (\d+)"),
    "DD - DD": re.compile(r"(\d+) - (\d+)"),
    "DD * D": re.compile(r"(\d+) \* (\d+)"),
    "DD + D * D": re.compile(r"(\d+) \+ (\d+) \* (\d+)"),
    "(DD - DD) * D": re.compile(r"\((\d+) - (\d+)\) \* (\d+)"),
    HARD_TEMPLATE: re.compile(r"(\d+) \* (\d+) - (\d+)"),
}
_NUMBER = re.compile(r"\d+")
_FINAL = re.compile(r"\s*FINAL\s*:", re.I)  # The course parser reads its last line case-insensitively.


def template(expression):
    """The course template of an expression, by the length of each number."""
    shape = _NUMBER.sub(lambda match: "D" * len(match.group()), expression.strip())
    if shape not in _PATTERNS:
        raise ValueError(f"Unexpected expression shape {expression!r}")
    return shape


def times(a, d):
    """One line for a * d, the multiplicand split by its tens and ones unless it is below 10 or ends in 0."""
    tens, ones = divmod(a, 10)
    if a < 10 or ones == 0:
        return f"{a} * {d} = {a * d}"
    return f"{a} * {d} = {tens * 10 * d} + {ones * d} = {a * d}"


def working(expression, fmt="borrow-hundred"):
    """The script's working lines for an expression (everything before `FINAL:`) and its value."""
    if fmt not in FORMATS:
        raise ValueError(f"Unknown script trace format {fmt!r}")
    shape = template(expression)
    numbers = [int(x) for x in _PATTERNS[shape].fullmatch(expression.strip()).groups()]
    if shape == "DD + DD":
        a, b = numbers
        return [f"{a} + {b} = {a + b}"], a + b
    if shape == "DD - DD":
        a, b = numbers
        return [f"{a} - {b} = {a - b}"], a - b
    if shape == "DD * D":
        a, d = numbers
        return [times(a, d)], a * d
    if shape == "DD + D * D":
        a, p, q = numbers
        return [f"{p} * {q} = {p * q}", f"{a} + {p * q} = {a + p * q}"], a + p * q
    if shape == "(DD - DD) * D":
        a, b, d = numbers
        return [f"{a} - {b} = {a - b}", times(a - b, d)], (a - b) * d
    a, b, c = numbers
    tens, ones = divmod(b, 10)
    lines = [times(a, tens * 10)]
    product = a * b
    if ones:
        left, right = a * tens * 10, a * ones
        head = right // 100 * 100 if right >= 100 else right // 10 * 10  # The leading place of the second product.
        if fmt == "carry-free" and head and right - head:  # `3990 + 513 = 4490 + 13 = 4503`
            lines += [times(a, ones), f"{left} + {right} = {left + head} + {right - head} = {product}"]
        else:
            lines += [times(a, ones), f"{left} + {right} = {product}"]
    if fmt == "single-subtract":
        return lines + [f"{product} - {c} = {product - c}"], product - c
    hundreds = product // 100
    if fmt == "carry-free" and product % 100 >= c:  # No borrow is needed: keep the hundreds as they are.
        high, low = hundreds * 100, product % 100
    elif hundreds < 1:
        raise ValueError(f"{expression}: borrowing a hundred needs a product of at least 100")
    else:
        high, low = (hundreds - 1) * 100, 100 + product % 100
    return lines + [f"{product} = {high} + {low}", f"{low} - {c} = {low - c}",
                    f"{high} + {low - c} = {product - c}"], product - c


def trace(expression, fmt="borrow-hundred"):
    """The full script-written completion, ending in the line the course parser reads."""
    lines, value = working(expression, fmt)
    return "\n".join(lines + [f"FINAL: {value}"])


def build_examples(train_rows, fmt):
    """One SFT example per training row; every final answer must equal its train.csv label under the course parser."""
    from reward import INVALID, parse_answer

    ids = [row["id"] for row in train_rows]
    if len(ids) != 1800 or len(set(ids)) != 1800 or not all(x.startswith("train_") for x in ids):
        raise ValueError("Script traces are written for the 1,800 train.csv questions only")
    examples, by_template = [], {shape: 0 for shape in _PATTERNS}
    for row in train_rows:
        text = trace(row["expression"], fmt)
        answer = parse_answer(text)
        if answer == INVALID or answer != int(row["answer"]):
            raise ValueError(f"{row['id']}: the script's final answer {answer} differs from the label {row['answer']}")
        examples.append({"id": row["id"], "expression": row["expression"], "completion": text,
                         "source": f"script {fmt}"})
        by_template[template(row["expression"])] += 1
    return examples, {"format": fmt, "examples": len(examples), "by_template": by_template,
                      "label_checked": "course parse_answer equals the train.csv answer for every example"}


DIGIT_WEIGHT = 3.0  # T136, T137 (node 11): SFT loss weight of an addition result's hundreds and thousands digits.


def addition_digit_weights(text):
    """Per-character SFT loss weights of a script solution: DIGIT_WEIGHT on the hundreds and thousands digits of every
    number an addition produces (the number after `x + y =`, in a product line or a sum line), 1 elsewhere. Of the
    Q32 wrong samples of T131 and T133, most differ first in such a digit (GPT, node 11)."""
    weights = [1.0] * len(text)
    start = 0
    for line in text.split("\n"):
        parts = line.split(" = ")
        offset = start
        for index, part in enumerate(parts):
            if index and " + " in parts[index - 1] and part.isdigit():
                for place in (2, 3):  # Counted from the units digit.
                    if len(part) > place:
                        weights[offset + len(part) - 1 - place] = DIGIT_WEIGHT
            offset += len(part) + len(" = ")
        start += len(line) + 1
    return weights


def _lines(text):
    """Stripped non-empty lines of a completion, without a last `FINAL:` line (any case, as the course parser reads it)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[:-1] if lines and _FINAL.match(lines[-1]) else lines


def _parsed(text):
    from reward import INVALID, parse_answer

    return parse_answer(text) != INVALID


def prefix_match(expression, text, fmt):
    """(lines of the completion's working that equal the script's from the start, script lines, exact working)."""
    reference = working(expression, fmt)[0]
    written = _lines(text)
    matched = 0
    for mine, theirs in zip(written, reference):
        if mine != theirs:
            break
        matched += 1
    return matched, len(reference), written == reference


def reward(expression, text, gold, fmt):
    """The GRPO reward of one completion against the script's solution and the train.csv label."""
    from reward import INVALID, parse_answer

    predicted = parse_answer(text)
    if predicted == INVALID:
        return 0.0
    matched, total, exact = prefix_match(expression, text, fmt)
    if predicted == int(gold):
        return EXACT_REWARD if exact else CORRECT_BASE + CORRECT_PREFIX * matched / total
    return WRONG_PREFIX * matched / total


def shape(lines):
    return [_NUMBER.sub("N", line) for line in lines]


def borrows(expression):
    """carry-free's branch for a multiply-subtract expression: whether the product's last two digits are below c."""
    a, b, c = (int(x) for x in _PATTERNS[HARD_TEMPLATE].fullmatch(expression.strip()).groups())
    return a * b % 100 < c


def in_shape(expression, text, fmt):
    """Whether a completion the course parser reads has the script's working lines, with any numbers in them. Under
    carry-free a multiply-subtract completion must also take the branch its own written product calls for: split it
    into round hundreds and a remainder that is 100 or more exactly when the product's last two digits are below c."""
    written = _lines(text)
    if not (_parsed(text) and shape(written) == shape(working(expression, fmt)[0])):
        return False
    if fmt != "carry-free" or template(expression) != HARD_TEMPLATE:
        return True
    product, high, low = (int(x) for x in _NUMBER.findall(written[-3]))
    c = int(_NUMBER.findall(expression)[2])
    return high % 100 == 0 and (low >= 100) == (product % 100 < c)


def adoption(rows, traces_path, fmt):
    """Shape, exact-working and unparsed counts of saved validation completions, by template. A completion the course
    parser cannot read is counted as unparsed only, never in shape or exact."""
    import json

    by_id = {row["id"]: row for row in rows}
    table = {name: {"rows": 0, "in_shape": 0, "exact": 0, "invalid": 0} for name in _PATTERNS}
    branches = {name: {"rows": 0, "in_shape": 0, "exact": 0} for name in ("borrow", "no_borrow")}
    with open(traces_path) as stream:
        for line in stream:
            item = json.loads(line)
            row = by_id[item["id"]]
            entry = table[template(row["expression"])]
            entry["rows"] += 1
            if not _parsed(item["completion"]):
                entry["invalid"] += 1
                continue
            shaped = in_shape(row["expression"], item["completion"], fmt)
            exact = prefix_match(row["expression"], item["completion"], fmt)[2]
            entry["in_shape"] += shaped
            entry["exact"] += exact
            if fmt == "carry-free" and template(row["expression"]) == HARD_TEMPLATE:
                branch = branches["borrow" if borrows(row["expression"]) else "no_borrow"]
                branch["in_shape"] += shaped
                branch["exact"] += exact
    if fmt == "carry-free":  # Rows by branch, read from the expression alone; unparsed completions count as out of shape.
        for row in rows:
            if template(row["expression"]) == HARD_TEMPLATE:
                branches["borrow" if borrows(row["expression"]) else "no_borrow"]["rows"] += 1
    result = {"format": fmt, "by_template": table, "hard_in_shape": table[HARD_TEMPLATE]["in_shape"],
              "hard_rows": table[HARD_TEMPLATE]["rows"], "invalid": sum(e["invalid"] for e in table.values())}
    if fmt == "carry-free":
        result["branches"] = branches
    return result
