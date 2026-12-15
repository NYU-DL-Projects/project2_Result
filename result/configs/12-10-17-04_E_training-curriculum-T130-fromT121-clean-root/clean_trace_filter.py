"""Final-answer-only + structural format trace filter and surface-digit skeletons.

Compliance policy (December 4, 2026):
- Never compute intermediate arithmetic values in Python (no x*y, x+y, x-y checks).
- Never write Python-computed numbers into SFT targets or collection prompts.
- Filter model completions strictly by surface structural wiring and exact final-answer
  match against the supplied train.csv label via the fixed starter parser.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

HARD = re.compile(r"(\d{2}) \* (\d{2}) - (\d{2})")
EQUATION = re.compile(r"\s*\(?\s*(-?\d+)\s*([*+-])\s*(-?\d+)\s*\)?\s*=\s*(-?\d+)\s*")

T45_HIGH_ERROR_TRAIN_IDS = (
    "train_0033", "train_0177", "train_0200", "train_0238", "train_0253",
    "train_0384", "train_0403", "train_0406", "train_0558", "train_0565",
    "train_0586", "train_0906", "train_0943", "train_0986", "train_1079",
    "train_1330", "train_1389", "train_1456", "train_1689",
)

T40_RUN = "12-04-12-42_C_sft-grpo-T40-fromT39-partials"
T43_RUN = "12-04-14-46_E_training-curriculum-T43-fromT40-carry-replay"
T45_RUN = "12-04-16-20_C_sft-grpo-T45-fromT40-expanded-partials"
UNIFORM_RUN = "12-04-10-15_C_sft-grpo-T38-fromT36-uniform"
T35_REF_RUN = "12-04-04-16_D_grpo-reward-sampling-T35-fromT21-reference"
T35_BIN_RUN = "12-04-05-10_D_grpo-reward-sampling-T35-fromT21-binary"
T47_CORPUS_FILENAME = "t47_clean_full1800_partials.jsonl"
T47_CORPUS_SHA256 = "33ee233bc689e6c1d6e3add3ad7b6191731937702b95b9a7f9abd22e470df45c"


def _split_two_digit_surface(digits):
    """Split a two-digit decimal string into its surface tens and ones strings without arithmetic."""
    if not re.fullmatch(r"\d{2}", digits):
        raise ValueError(f"Expected two-digit string, got {digits!r}")
    return f"{digits[0]}0", digits[1]


def _normalize_lines(text):
    translated = text.translate(str.maketrans("×−", "*-"))
    return [line.strip() for line in translated.strip().splitlines() if line.strip()]


def _parse_final_strict(text, expected_answer):
    """Check exact starter FINAL line match without invoking external arithmetic.

    The course parser must read the same answer from the raw text (Level 2: the final answer is checked with the fixed
    starter parser), so a final line the normalization below would accept, such as full-width digits, is refused.
    """
    from reward import parse_answer  # The starter kit's fixed parser; the kit is on the path wherever this runs.
    if parse_answer(text) != int(expected_answer):
        return False
    lines = _normalize_lines(text)
    if not lines:
        return False
    final_lines = [line for line in lines if line.startswith("FINAL:")]
    if len(final_lines) != 1:
        return False
    match = re.fullmatch(r"FINAL:\s*([+-]?\d{1,6})", lines[-1])
    return bool(match and int(match.group(1)) == int(expected_answer))


def surface_partial_products(expression, lines):
    """The two product results when `lines` multiply one factor by the surface tens and ones of the other, else None.

    Compares operands only: which numbers appear on each side of `*`. The results are returned as written.
    """
    hard_match = HARD.fullmatch(expression)
    eqs = [EQUATION.fullmatch(line) for line in lines]
    if not hard_match or len(lines) != 2 or not all(eqs) or any(e.group(2) != "*" for e in eqs):
        return None
    a_str, b_str, _ = hard_match.groups()
    a_t, a_o = _split_two_digit_surface(a_str)
    b_t, b_o = _split_two_digit_surface(b_str)
    a, b = int(a_str), int(b_str)
    splits = [
        sorted([sorted((a, int(b_t))), sorted((a, int(b_o)))]),
        sorted([sorted((b, int(a_t))), sorted((b, int(a_o)))]),
    ]
    terms = sorted(sorted((int(e.group(1)), int(e.group(3)))) for e in eqs)
    return [e.group(4) for e in eqs] if terms in splits else None


def format_only_partial_products(row, text):
    """Accept 4-equation partial-product traces by surface structure + train.csv final answer ONLY."""
    hard_match = HARD.fullmatch(row["expression"])
    if not hard_match or not _parse_final_strict(text, row["answer"]):
        return False
    c = int(hard_match.group(3))
    lines = _normalize_lines(text)
    if len(lines) != 5:
        return False
    eqs = [EQUATION.fullmatch(line) for line in lines[:-1]]
    if not all(eqs):
        return False
    parts = [(int(e.group(1)), e.group(2), int(e.group(3)), int(e.group(4))) for e in eqs]
    if [p[1] for p in parts] != ["*", "*", "+", "-"]:
        return False
    products = surface_partial_products(row["expression"], lines[:2])
    add_x, _, add_y, prod_str_val = parts[2]
    sub_x, _, sub_y, final_val = parts[3]
    return (
        products is not None
        and sorted((add_x, add_y)) == sorted(int(p) for p in products)
        and (sub_x, sub_y, final_val) == (prod_str_val, c, int(row["answer"]))
    )


def format_only_split_subtraction(row, text, *, order="any"):
    """Accept 5-equation split-subtraction traces (or 4-eq when ones digit is 0) by surface structure + final answer ONLY.

    Zero Python arithmetic on intermediate values: checks only surface digit splitting of b and c,
    chained equation wiring (RHS of step k appears as LHS of step k+1), and FINAL == train.csv answer.
    """
    hard_match = HARD.fullmatch(row["expression"])
    if not hard_match or not _parse_final_strict(text, row["answer"]):
        return False
    c_t_str, c_o_str = _split_two_digit_surface(hard_match.group(3))
    c_t, c_o = int(c_t_str), int(c_o_str)
    if c_o == 0:
        return format_only_partial_products(row, text)
    lines = _normalize_lines(text)
    if len(lines) != 6:
        return False
    eqs = [EQUATION.fullmatch(line) for line in lines[:-1]]
    if not all(eqs):
        return False
    parts = [(int(e.group(1)), e.group(2), int(e.group(3)), int(e.group(4))) for e in eqs]
    if [p[1] for p in parts] != ["*", "*", "+", "-", "-"]:
        return False
    products = surface_partial_products(row["expression"], lines[:2])
    add_x, _, add_y, prod_val = parts[2]
    s1_x, _, s1_y, mid_val = parts[3]
    s2_x, _, s2_y, final_val = parts[4]
    if products is None or sorted((add_x, add_y)) != sorted(int(p) for p in products):
        return False
    if s1_x != prod_val or s2_x != mid_val or final_val != int(row["answer"]):
        return False
    allowed_orders = {
        "tens_first": ((c_t, c_o),),
        "ones_first": ((c_o, c_t),),
        "any": ((c_t, c_o), (c_o, c_t)),
    }
    if order not in allowed_orders:
        raise ValueError(f"Unknown split-subtraction order: {order!r}")
    return (s1_y, s2_y) in allowed_orders[order]


def format_only_non_hard(row, text):
    """Accept connected 1- or 2-equation traces on non-hard templates by surface structure + final answer ONLY."""
    from group_recipes import first_operation

    if not _parse_final_strict(text, row["answer"]):
        return False
    segments = _normalize_lines(text)
    final = int(row["answer"])
    expression = row["expression"]
    first = first_operation(expression)
    if first and " + " in expression and " * " in expression and len(segments) == 2:
        addend = expression.split(" + ")[0]
        chain = re.fullmatch(re.escape(expression + " = " + addend + " + ") + r"(\d+) = (-?\d+)", segments[0])
        if chain:
            value, answer = chain.groups()
            segments = [first + " = " + value, f"{addend} + {value} = {answer}", segments[-1]]
    if len(segments) != (3 if first else 2):
        return False
    if first and " + " in expression and " * " in expression:
        addend = expression.split(" + ")[0]
        prefix = expression + " = " + addend + " + "
        if segments[0].startswith(prefix) and segments[0][len(prefix):].isdigit():
            segments[0] = first + " = " + segments[0][len(prefix):]
    equations = []
    for line in segments[:-1]:
        match = EQUATION.fullmatch(line)
        if not match:
            return False
        equations.append(match.groups())
    left, op, right, middle = equations[0]
    target = first or expression
    if f"{left} {op} {right}" != target and not (op in "+*" and f"{right} {op} {left}" == target):
        return False
    if not first:
        return int(middle) == final
    a, op2, b, end = equations[1]
    remaining = expression.replace("(" + first + ")", middle).replace(first, middle)
    if f"{a} {op2} {b}" != remaining and not (op2 in "+*" and f"{b} {op2} {a}" == remaining):
        return False
    return int(end) == final


def format_only_working(row, text, *, allow_split_subtraction=False):
    """Final-answer-only + structural filter across all six templates (zero intermediate Python arithmetic)."""
    if HARD.fullmatch(row["expression"]):
        if allow_split_subtraction and format_only_split_subtraction(row, text, order="any"):
            return True
        return format_only_partial_products(row, text)
    return format_only_non_hard(row, text)


def split_subtraction_skeleton(expression, *, mode="tens_first"):
    """Build a surface-digit-only equation skeleton for training-set self-sampling.

    Splits only surface decimal digits of input operands; never computes any numeric result
    and never includes the ground-truth answer.
    """
    hard_match = HARD.fullmatch(expression)
    if not hard_match:
        raise ValueError(f"Expected DD * DD - DD expression, got {expression!r}")
    a_str, b_str, c_str = hard_match.groups()
    a_t, a_o = _split_two_digit_surface(a_str)
    b_t, b_o = _split_two_digit_surface(b_str)
    c_t, c_o = _split_two_digit_surface(c_str)
    if mode == "swap_tens_first":
        f1, f2_t, f2_o = b_str, a_t, a_o
        sub_order = "tens_first"
    elif mode in ("tens_first", "ones_first"):
        f1, f2_t, f2_o = a_str, b_t, b_o
        sub_order = mode
    else:
        raise ValueError(f"Unknown skeleton mode: {mode!r}")

    if c_o == "0":
        return (
            f"Calculate {expression}. Write ONLY these 5 lines, replacing each ___ with an integer. "
            "No words, no LaTeX:\n"
            f"{f1} * {f2_t} = ___\n"
            f"{f1} * {f2_o} = ___\n"
            "___ + ___ = ___\n"
            f"___ - {c_str} = ___\n"
            "FINAL: ___"
        )
    s1, s2 = (c_t, c_o) if sub_order == "tens_first" else (c_o, c_t)
    return (
        f"Calculate {expression}. Write ONLY these 6 lines, replacing each ___ with an integer. "
        "No words, no LaTeX:\n"
        f"{f1} * {f2_t} = ___\n"
        f"{f1} * {f2_o} = ___\n"
        "___ + ___ = ___\n"
        f"___ - {s1} = ___\n"
        f"___ - {s2} = ___\n"
        "FINAL: ___"
    )


def trace_rank(seed, namespace, key):
    """Deterministic tie-break order shared by every corpus built under T47's rule."""
    return sha256(f"{seed}|{namespace}|{key}".encode()).digest()


def build_full_corpus(result_root, train_rows, sft_run, rollout_sources, holdout_runs, seed=42):
    """Build a full-1,800 SFT corpus strictly via final-answer-only + surface-format filtering.

    Zero Python intermediate arithmetic: reads archived verbatim model completions on train.csv IDs
    only (never validation or test) and keeps only completions matching format_only_working(). Sources
    are tried in priority order: `sft_run`'s SFT examples, then the `(label, groups.jsonl)` rollout logs
    in `rollout_sources`, then the holdout greedy predictions of `holdout_runs` (latest step first).
    """
    by_id = {row["id"]: row for row in train_rows}
    if len(by_id) != 1800:
        raise ValueError(f"Expected 1,800 unique train.csv questions, found {len(by_id)}")

    def rank(key, namespace):
        return trace_rank(seed, namespace, key)

    chosen = {}
    # Priority 1: the SFT examples of `sft_run` (re-filtered strictly by final-answer-only + format).
    sft_examples = result_root / "configs" / sft_run / "sft-examples.jsonl"
    if sft_examples.is_file():
        for line in sft_examples.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            tid = item["id"]
            if tid in by_id and format_only_working(by_id[tid], item["completion"]):
                chosen[tid] = {"id": tid, "expression": by_id[tid]["expression"],
                               "completion": item["completion"], "source_run": f"{sft_run}/sft-examples"}

    # Priority 2: archived training GRPO rollouts.
    candidates = {}
    for src_index, (label, gpath) in enumerate(rollout_sources):
        if not gpath.is_file():
            continue
        for line in gpath.read_text().splitlines():
            group = json.loads(line)
            tid = group["train_id"]
            if tid not in by_id or tid in chosen:
                continue
            row = by_id[tid]
            for draw in group["draws"]:
                if draw.get("base") != 1:
                    continue
                text = draw["completion"]
                if not format_only_working(row, text):
                    continue
                score = (src_index, rank(text, "t47-clean-trace"))
                if tid not in candidates or score < candidates[tid][0]:
                    candidates[tid] = (score, {"id": tid, "expression": row["expression"],
                                               "completion": text, "source_run": label})
    for tid, (_, item) in candidates.items():
        chosen[tid] = item

    # Priority 3: archived holdout evaluations (strictly train.csv questions).
    for run_name in holdout_runs:
        stage_dir = result_root / "evaluations/holdout" / run_name / "grpo"
        if not stage_dir.is_dir():
            continue
        for pred_path in sorted(stage_dir.glob("step-*/predictions.jsonl"), reverse=True):
            for line in pred_path.read_text().splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                tid = obj.get("id")
                if tid not in by_id or tid in chosen:
                    continue
                row = by_id[tid]
                text = obj.get("completion", "")
                if format_only_working(row, text):
                    chosen[tid] = {"id": tid, "expression": row["expression"],
                                   "completion": text, "source_run": f"{run_name}/holdout/{pred_path.parent.name}"}

    return [chosen[tid] for tid in sorted(chosen, key=lambda key: rank(key, "t47-clean-order"))]


def build_clean_full1800_partials(result_root, train_rows, seed=42):
    """T47's corpus: T40 SFT examples, T40/T45/T43/T39-uniform rollouts, then T40 and T35 holdout predictions."""
    logs = result_root / "logs"
    rollouts = ((f"{T40_RUN}/grpo", logs / T40_RUN / "grpo/groups.jsonl"),
                (f"{T45_RUN}/grpo", logs / T45_RUN / "grpo/groups.jsonl"),
                (f"{T43_RUN}/grpo", logs / T43_RUN / "groups.jsonl"),
                (f"{UNIFORM_RUN}/grpo", logs / UNIFORM_RUN / "grpo/groups.jsonl"))
    return build_full_corpus(result_root, train_rows, T40_RUN, rollouts, (T40_RUN, T35_REF_RUN, T35_BIN_RUN), seed)


def load_and_verify_clean_corpus(path, train_rows, expected_sha256=None):
    """Load and verify a clean final-answer-only corpus strictly on train.csv IDs."""
    from group_recipes import template_of, TEMPLATES

    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Clean corpus SHA-256 mismatch: {digest} != {expected_sha256}")
    by_id = {row["id"]: row for row in train_rows}
    examples = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    seen = set()
    for item in examples:
        tid = item["id"]
        if tid in seen or tid not in by_id:
            raise ValueError(f"Duplicate or non-train ID in clean corpus: {tid}")
        seen.add(tid)
        row = by_id[tid]
        if item["expression"] != row["expression"]:
            raise ValueError(f"Expression mismatch for {tid}")
        if not format_only_working(row, item["completion"]):
            raise ValueError(f"Unverified completion for {tid}")
    by_template = Counter(template_of(item["expression"]) for item in examples)
    by_source = Counter(item.get("source_run", "unknown") for item in examples)
    summary = {
        "examples": len(examples),
        "sha256": digest,
        "filter_policy": "final_answer_only_plus_surface_format",
        "by_template": {t: by_template[t] for t in TEMPLATES},
        "by_source": dict(sorted(by_source.items())),
    }
    return examples, summary
