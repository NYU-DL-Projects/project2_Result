"""T55: finer multiplication and borrow steps, collected and filtered under the Level-2 rules.

Target format. The other three templates keep T47's traces unchanged.
  DD * D          79 * 9 = 630 + 81 = 711
  (DD - DD) * D   43 - 17 = 26
                  26 * 6 = 120 + 36 = 156
  DD * DD - DD    57 * 70 = 3500 + 490 = 3990
                  57 * 9 = 450 + 63 = 513
                  3990 + 513 = 4503
                  4503 - 22 = 4400 + 103 - 22 = 4400 + 81 = 4481
A two-digit left factor is split into tens and ones unless it ends in 0 or the multiplier starts with 0 or 1.
The last subtraction writes the sum as its hundreds part plus its last two digits and moves 100 into the last
two digits when they are smaller than the subtrahend.

Level-2 rules (Sorry-Monkey's line, December 5, 2026):
- A collection prompt shows the expression, surface digit splits of its operands (57 -> 50 and 7) and blanks.
  It never contains a value computed from the operands.
- A completion is kept only when its lines have the required surface shape (copied numbers, place-value
  zeros) and the fixed course parser reads the supplied train.csv answer.
- No intermediate value is computed here. The module has no multiplication, subtraction, floor division or
  modulo operator (`/` only joins paths), which Archive/test/test_t55_fine_steps.py checks.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from clean_trace_filter import T47_CORPUS_SHA256, _normalize_lines, format_only_non_hard
from group_recipes import TEMPLATES, template_of
from group_workflow import read_rows, write_json

FINE_TEMPLATES = ("DD * D", "(DD - DD) * D", "DD * DD - DD")
# Each round samples the still uncovered questions: (factor split for DD * DD - DD, draws, temperature).
ROUNDS = (("second", 8, 0.7), ("first", 8, 0.7), ("second", 16, 1.0), ("first", 16, 1.0))
PROMPTS_PER_CALL = {8: 8, 16: 4}  # 64 sequences per generate call.
COVERAGE_GATE = 150  # Minimum SFT examples in each changed template before training starts.
SFT_GATE = 285  # Minimum SFT-only validation score before the GRPO stage starts.
CORPUS_FILE = "sft-examples.jsonl"
CORPUS_TITLE = ("T55 SFT corpus (T47 traces where they fit, otherwise skeleton-collected traces; "
                "final answer and surface shape only)")
SINGLE = re.compile(r"(\d{2}) \* (\d)")
DIFFERENCE = re.compile(r"\((\d{2}) - (\d{2})\) \* (\d)")
HARD = re.compile(r"(\d{2}) \* (\d{2}) - (\d{2})")
SKELETON = ("Calculate {expression}. {guide}Write exactly these lines, copying every number shown and "
            "replacing each ___ with a number:\n{lines}")


def _tens(digits):
    return digits[0] + "0"


def _ones(digits):
    return digits[1]


def split_needed(left, multiplier):
    """Split a two-digit left factor unless it ends in 0 or the multiplier starts with 0 or 1."""
    return len(left) == 2 and left[1] != "0" and multiplier[0] not in "01"


def product_line(line, left, multiplier):
    """Result text of `left * multiplier` written in the T55 shape, or None."""
    head = re.escape(f"{left} * {multiplier} = ")
    if not split_needed(left, multiplier):
        match = re.fullmatch(head + r"(\d+)", line)
        return match[1] if match else None
    match = re.fullmatch(head + r"(\d+) \+ (\d+) = (\d+)", line)
    if not match:
        return None
    tens_part, ones_part, result = match.groups()
    zeros = multiplier[len(multiplier.rstrip("0")):]
    if not tens_part.endswith(zeros + "0") or not ones_part.endswith(zeros):
        return None
    return result


def borrow_line(line, total, subtrahend):
    """Result text of the rewritten last subtraction, or None. Checks only copied digits."""
    match = re.fullmatch(re.escape(f"{total} - {subtrahend} = ") + r"(\d+) \+ (\d+) "
                         + re.escape(f"- {subtrahend} = ") + r"(\d+) \+ (\d+) = (\d+)", line)
    if not match:
        return None
    high, low, high_again, _, result = match.groups()
    if high_again != high:
        return None
    last_two = total[-2:]
    kept = total[:-2] + "00" if len(total) > 2 else "0"
    if high == kept and low == (last_two.lstrip("0") or "0"):
        return result
    if low == "1" + last_two and high != kept and (high == "0" or high.endswith("00")):
        return result
    return None


def _hard_result(lines, a, b, c):
    for left, right in ((a, b), (b, a)):
        first = product_line(lines[0], left, _tens(right))
        second = product_line(lines[1], left, _ones(right))
        if first is not None and second is not None:
            break
    else:
        return None
    total = re.fullmatch(re.escape(f"{first} + {second} = ") + r"(\d+)", lines[2])
    return borrow_line(lines[3], total[1], c) if total else None


def fine_shape(expression, text):
    """Whether a completion for a changed template has the T55 shape. Reads no label."""
    lines = _normalize_lines(text)
    result = None
    if match := SINGLE.fullmatch(expression):
        if len(lines) == 2:
            result = product_line(lines[0], *match.groups())
    elif match := DIFFERENCE.fullmatch(expression):
        a, b, d = match.groups()
        first = re.fullmatch(re.escape(f"{a} - {b} = ") + r"(\d+)", lines[0]) if len(lines) == 3 else None
        if first:
            result = product_line(lines[1], first[1], d)
    elif match := HARD.fullmatch(expression):
        if len(lines) == 5:
            result = _hard_result(lines, *match.groups())
    else:
        raise ValueError(f"{expression} keeps the T47 format")
    return result is not None and lines[-1] == f"FINAL: {result}"


def accepted(row, text):
    """Keep a training completion: T55 surface shape and the parsed final answer equals the supplied label."""
    from reward import INVALID, parse_answer

    expression = row["expression"]
    if template_of(expression) not in FINE_TEMPLATES:
        return format_only_non_hard(row, text)
    answer = parse_answer(text)
    return answer != INVALID and answer == int(row["answer"]) and fine_shape(expression, text)


def _product_skeleton(left, multiplier, label):
    if split_needed(left, multiplier):
        return (f"{left} * {multiplier} = ___ + ___ = ___",
                f"{label}: the blanks are {_tens(left)} * {multiplier}, then {_ones(left)} * {multiplier}, "
                "then their sum. ")
    return f"{left} * {multiplier} = ___", ""


def skeleton(expression, mode="second"):
    """Collection prompt with surface digit splits of the operands and blanks. Contains no computed value."""
    if mode not in ("second", "first"):
        raise ValueError(f"Unknown factor split {mode!r}")
    if match := SINGLE.fullmatch(expression):
        line, guide = _product_skeleton(*match.groups(), "Line 1")
        lines = [line]
    elif match := DIFFERENCE.fullmatch(expression):
        a, b, d = match.groups()
        lines = [f"{a} - {b} = ___"]
        if d in "01":
            lines.append(f"___ * {d} = ___")
            guide = ""
        else:
            lines.append(f"___ * {d} = ___ + ___ = ___")
            guide = (f"Line 2 starts with the line 1 result. If it has two digits and does not end in 0, the blanks "
                     f"are its tens part * {d}, then its ones part * {d}, then their sum; otherwise write "
                     f"___ * {d} = ___. ")
    elif match := HARD.fullmatch(expression):
        a, b, c = match.groups()
        left, right = (a, b) if mode == "second" else (b, a)
        first, first_guide = _product_skeleton(left, _tens(right), "Line 1")
        second, second_guide = _product_skeleton(left, _ones(right), "Line 2")
        lines = [first, second, "___ + ___ = ___", f"___ - {c} = ___ + ___ - {c} = ___ + ___ = ___"]
        guide = (first_guide + second_guide + "Line 3 adds the results of lines 1 and 2. Line 4 starts with the "
                 "line 3 result: write it as its hundreds part plus its last two digits. If the last two digits "
                 f"are less than {c}, move 100 from the hundreds part to the last two digits. Subtract {c} from "
                 "the last two digits, then add the hundreds part back. ")
    else:
        raise ValueError(f"{expression} keeps the T47 format")
    lines.append("FINAL: ___")
    return SKELETON.format(expression=expression, guide=guide, lines="\n".join(lines))


def load_parent(path):
    """T47's verbatim SFT traces by training ID, checked against the archived corpus hash."""
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != T47_CORPUS_SHA256:
        raise ValueError(f"{path} is not the archived T47 corpus")
    return {item["id"]: item["completion"] for item in map(json.loads, payload.decode().splitlines())}


def parent_corpus(root, source_id):
    """The archived T47 corpus: on Drive under manifests or the T47 run's configs, or in this checkout."""
    from clean_trace_filter import T47_CORPUS_FILENAME

    candidates = [Path(root) / "manifests" / T47_CORPUS_FILENAME,
                  Path(root) / "configs" / source_id / "sft-examples.jsonl",
                  Path(__file__).resolve().parents[2] / "result/manifests" / T47_CORPUS_FILENAME]
    found = next((p for p in candidates if p.is_file() and sha256(p.read_bytes()).hexdigest() == T47_CORPUS_SHA256), None)
    if found is None:
        raise FileNotFoundError(f"Place the T47 corpus (SHA-256 {T47_CORPUS_SHA256}) in {Path(root) / 'manifests'}")
    return found


def pending_ids(rows, parent):
    """Changed-template training IDs whose T47 trace does not already fit the T55 shape."""
    return [row["id"] for row in rows if template_of(row["expression"]) in FINE_TEMPLATES
            and not accepted(row, parent.get(row["id"], ""))]


def build_corpus(rows, parent, found, seed=42):
    """One trace per covered training ID: T47's own trace when it already fits, else the first collected one."""
    examples = []
    for row in rows:
        key = row["id"]
        text = parent.get(key)
        if text is not None and accepted(row, text):
            source = "T47 corpus"
        elif key in found:
            text = found[key]["completion"]
            source = f"collection round {found[key]['round']} ({found[key]['mode']})"
        else:
            continue
        examples.append({"id": key, "expression": row["expression"], "completion": text, "source": source})
    examples.sort(key=lambda item: sha256(f"{seed}|t55-order|{item['id']}".encode()).digest())
    return examples


def coverage(rows, examples):
    totals = Counter(template_of(row["expression"]) for row in rows)
    kept = Counter(template_of(item["expression"]) for item in examples)
    collected = Counter(template_of(item["expression"]) for item in examples if item["source"] != "T47 corpus")
    return {"examples": len(examples), "gate": COVERAGE_GATE,
            "gate_passed": all(kept[t] >= COVERAGE_GATE for t in FINE_TEMPLATES),
            "by_template": {t: {"questions": totals[t], "examples": kept[t], "collected": collected[t]}
                            for t in TEMPLATES}}


def load_examples(train_rows, path):
    """Re-check every saved example before SFT. Returns the examples and a corpus summary."""
    by_id = {row["id"]: row for row in train_rows}
    payload = Path(path).read_bytes()
    examples = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    ids = [item["id"] for item in examples]
    if not examples or len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
        raise ValueError("The T55 corpus needs unique train.csv IDs")
    for item in examples:
        row = by_id[item["id"]]
        if item["expression"] != row["expression"] or not accepted(row, item["completion"]):
            raise ValueError(f"T55 example {item['id']} fails the Level-2 filter")
    counts = Counter(template_of(item["expression"]) for item in examples)
    sources = Counter("T47 corpus" if item["source"] == "T47 corpus" else "collection" for item in examples)
    return examples, {"examples": len(examples), "by_template": {t: counts[t] for t in TEMPLATES},
                      "sources": dict(sources), "filter_policy": "final_answer_only_plus_surface_format",
                      "file_sha256": sha256(payload).hexdigest()}


def adoption(rows, traces_path):
    """Greedy completions written in the T55 shape, per changed template. Reads no label."""
    expressions = {row["id"]: row["expression"] for row in rows}
    table = {template: Counter() for template in FINE_TEMPLATES}
    for line in Path(traces_path).read_text().splitlines():
        item = json.loads(line)
        expression = expressions[item["id"]]
        template = template_of(expression)
        if template in table:
            table[template].update(questions=1, fine_shape=fine_shape(expression, item["completion"]),
                                   unfinished=not item.get("finished", True))
    return {template: {key: int(counts[key]) for key in ("questions", "fine_shape", "unfinished")}
            for template, counts in table.items()}


def collect(kit, adapter, parent_path, output, seed):
    """Sample the uncovered changed-template training questions with the parent adapter and save the corpus."""
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed
    from group_model import completion_length, load_model

    rows = read_rows(kit / "train.csv")
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != 1800:
        raise ValueError("Expected the 1,800 unique course training IDs")
    parent = load_parent(parent_path)
    pending = pending_ids(rows, parent)
    print(f"Questions to collect: {len(pending)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    base, tok = load_model("auto")
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    model.requires_grad_(False)
    found, rounds = {}, []
    with (output / "candidates.jsonl").open("x") as stream:
        for number, (mode, samples, temperature) in enumerate(ROUNDS, 1):
            todo = [key for key in pending if key not in found]
            if not todo:
                break
            set_seed(seed + 5500 + number)
            config = GenerationConfig(max_new_tokens=128, do_sample=True, temperature=temperature, top_p=1.0,
                                      top_k=None, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                                      eos_token_id=tok.eos_token_id)
            size = PROMPTS_PER_CALL[samples]
            for start in range(0, len(todo), size):
                batch = [key for key in todo[start:start + size] for _ in range(samples)]
                prompts = [tok.apply_chat_template([{"role": "user", "content": skeleton(by_id[key]["expression"], mode)}],
                                                   tokenize=False, add_generation_prompt=True) for key in batch]
                inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    ids = model.generate(**inputs, generation_config=config, use_cache=True)
                generated = ids[:, inputs["input_ids"].shape[1]:]
                texts = tok.batch_decode(generated, skip_special_tokens=True)
                for key, tokens, text in zip(batch, generated.tolist(), texts, strict=True):
                    length, finished = completion_length(tokens, {tok.eos_token_id})
                    kept = finished and accepted(by_id[key], text)
                    stream.write(json.dumps({"id": key, "round": number, "mode": mode, "temperature": temperature,
                                             "completion": text, "tokens": length, "finished": finished,
                                             "accepted": kept}) + "\n")
                    if kept and key not in found:
                        found[key] = {"completion": text, "round": number, "mode": mode}
                stream.flush()
            covered = Counter(template_of(by_id[key]["expression"]) for key in found)
            rounds.append({"round": number, "mode": mode, "samples": samples, "temperature": temperature,
                           "questions": len(todo), "covered": {t: covered[t] for t in FINE_TEMPLATES}})
            print(json.dumps(rounds[-1]), flush=True)
    examples = build_corpus(rows, parent, found, seed)
    (output / CORPUS_FILE).write_text("".join(json.dumps(item, ensure_ascii=True) + "\n" for item in examples))
    report = {**coverage(rows, examples), "pending_at_start": len(pending), "rounds": rounds,
              "adapter_sha256": sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
              "parent_corpus_sha256": T47_CORPUS_SHA256}
    write_json(output / "coverage.json", report)
    print(json.dumps({key: report[key] for key in ("examples", "gate_passed", "by_template")}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect"])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--parent-corpus", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    collect(args.kit, args.adapter, args.parent_corpus, args.output, args.seed)


if __name__ == "__main__":
    main()
